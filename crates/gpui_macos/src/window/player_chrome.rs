use super::*;
use objc2::MainThreadOnly;
use objc2_app_kit::{NSAnimationContext, NSAppearanceCustomization};
use objc2_foundation::NSIntersectionRect;

#[derive(Default)]
pub(super) struct PlayerChrome {
    pub(super) parked: Option<Retained<NSWindow>>,
    pub(super) buttons_hidden: bool,
    pub(super) button_opacity: Option<f32>,
    /// AppKit owns the window from will-enter until did-exit (including cancelled transitions).
    pub(super) fullscreen: bool,
    /// The requested windowed level. Sheets and popups keep their own native roles.
    pub(super) windowed_level: Option<NSInteger>,
    /// An attached window with an explicit level stays at least as high as its parent.
    /// Without a request, AppKit popups and foreign windows keep their native level.
    pub(super) child_level_floor: Option<NSInteger>,
    switching_panel: bool,
    swap_on_show: bool,
    shown_with_owner: Vec<objc2::rc::Weak<NSWindow>>,
    hidden_children: Vec<objc2::rc::Weak<NSWindow>>,
    window_update: Option<WindowUpdate>,
    pub(super) windowed_behavior: Option<NSWindowCollectionBehavior>,
    pub(super) cover: Option<Retained<NSView>>,
}

struct WindowUpdate(Retained<AnyObject>);

impl Drop for WindowUpdate {
    fn drop(&mut self) {
        unsafe {
            let center: *mut AnyObject = msg_send![class!(NSNotificationCenter), defaultCenter];
            let _: () = msg_send![center, removeObserver: &*self.0];
        }
    }
}

impl PlayerChrome {
    pub(super) fn stop_observing(&mut self) {
        self.window_update.take();
    }

    fn watch_visibility(&mut self, state: &Rc<Mutex<MacWindowState>>) {
        if self.window_update.is_some() {
            return;
        }
        let weak = Rc::downgrade(state);
        let block = RcBlock::new(move |_: NonNull<AnyObject>| {
            let Some(state) = weak.upgrade() else { return };
            let Some(mut s) = state.try_lock() else {
                return;
            };
            if s.player_chrome.switching_panel || s.closed.load(Ordering::Acquire) {
                return;
            }
            let window = s.native_window();
            let ready = window.isVisible() && !window.isMiniaturized();
            let retry = s.player_chrome.swap_on_show && ready;
            let mut shown = Vec::new();
            s.player_chrome.hidden_children.retain(|weak| {
                let Some(child) = weak.load() else {
                    return false;
                };
                if child.parentWindow().is_some() {
                    return false;
                }
                if ready && child.isVisible() {
                    shown.push(child);
                    return false;
                }
                true
            });
            if retry {
                s.player_chrome.swap_on_show = false;
            }
            if !s.player_chrome.swap_on_show && s.player_chrome.hidden_children.is_empty() {
                s.player_chrome.stop_observing();
            }
            drop(s);
            if retry {
                sync_panel(&state);
            }
            if !shown.is_empty() {
                let owner = state.lock().native_window().retain();
                for child in shown {
                    // A client may have reparented this child while the owner was switching.
                    if child.parentWindow().is_none() {
                        let frame = child.frame();
                        let level = attached_level(&child, owner.level());
                        unsafe {
                            owner.addChildWindow_ordered(&child, NSWindowOrderingMode::Above)
                        };
                        set_level(&child, level);
                        child.setFrameOrigin(frame.origin);
                    }
                }
            }
        });
        // AppKit posts this after processing window updates, even if a window was shown
        // behind another and its occlusion state did not change.
        unsafe {
            let center: *mut AnyObject = msg_send![class!(NSNotificationCenter), defaultCenter];
            let token: *mut AnyObject = msg_send![center,
                addObserverForName: ns_string("NSApplicationDidUpdateNotification"),
                object: ptr::null_mut::<AnyObject>(), queue: ptr::null_mut::<AnyObject>(),
                usingBlock: &*block
            ];
            self.window_update = Retained::retain(token).map(WindowUpdate);
        }
    }
}

pub(super) extern "C" fn cannot_become_main(_: &AnyObject, _: Sel) -> Bool {
    Bool::NO
}

pub(super) fn is_workspace_panel(window: &AnyObject) -> bool {
    // AppKit can install a KVO subclass on either window during a fullscreen transition.
    unsafe { msg_send![window, isKindOfClass: WORKSPACE_PANEL_CLASS] }
}

pub(super) fn for_kind(kind: &WindowKind) -> PlayerChrome {
    let windowed_level = match kind {
        WindowKind::Normal => Some(NSNormalWindowLevel),
        WindowKind::Floating => Some(NSFloatingWindowLevel),
        _ => None,
    };
    PlayerChrome {
        windowed_level,
        child_level_floor: windowed_level,
        ..PlayerChrome::default()
    }
}

pub(super) extern "C" fn sheet_ended(this: &AnyObject, _: Sel, _: *mut AnyObject) {
    let state = unsafe { get_window_state(this) };
    sync_panel(&state);
}

#[expect(
    deprecated,
    reason = "Older dragging sources still offer NSFilenamesPboardType"
)]
pub(super) fn register_drag_types(window: &NSWindow) {
    unsafe {
        window.registerForDraggedTypes(&NSArray::from_slice(&[
            NSFilenamesPboardType,
            &NSString::from_str("public.file-url"),
            &NSString::from_str("public.utf8-plain-text"),
            &NSString::from_str("public.url"),
            &NSString::from_str("public.html"),
            &NSString::from_str(crate::drag_source::NATIVE_MARKER),
        ]));
    }
}

pub(super) fn show_buttons(state: &MacWindowState, visible: bool) {
    if let Some(buttons) = state.traffic_light_buttons() {
        let mut changed = false;
        for button in [buttons.close, buttons.minimize, buttons.zoom] {
            let opacity = f64::from(state.player_chrome.button_opacity.unwrap_or(1.));
            // An inactive window's buttons are drawn by sublayers with a plus-darker compositing
            // filter. With group opacity, any alpha below 1 flattens them into an offscreen group,
            // where the filter blends with transparency and the buttons turn light grey. Apply the
            // opacity to each sublayer instead. AppKit can recreate the buttons, so set it every time.
            unsafe {
                let layer: *mut AnyObject = msg_send![&*button, layer];
                if !layer.is_null() {
                    let _: () = msg_send![layer, setAllowsGroupOpacity: Bool::NO];
                }
            }
            if button.alphaValue() != opacity {
                button.setAlphaValue(opacity);
            }
            if button.isHidden() == visible {
                button.setHidden(!visible);
                button.updateTrackingAreas();
                changed = true;
            }
        }
        if changed {
            let view = unsafe { &*state.native_view.as_ptr().cast::<NSView>() };
            state.native_window().invalidateCursorRectsForView(view);
        }
    }
}

pub(super) fn settle_traffic_lights(state: &Rc<Mutex<MacWindowState>>) {
    let window = {
        let state = state.lock();
        (state.traffic_light_position.is_some()
            && !state.player_chrome.fullscreen
            && state.native_window().isVisible()
            && !state.is_fullscreen())
        .then(|| state.native_window().retain())
    };
    if let Some(window) = &window {
        // Changing a standard button's alpha or visibility can queue a title-bar layout that resets its frame.
        // Layout may call the GPUI view, so finish it outside the window-state lock.
        window.layoutIfNeeded();
    }
    let mut state = state.lock();
    if state.closed.load(Ordering::Acquire) {
        return;
    }
    state.move_traffic_light();
    if window.is_some() {
        let view = unsafe { &*state.native_view.as_ptr().cast::<NSView>() };
        state.native_window().invalidateCursorRectsForView(view);
    }
}

pub(super) fn buttons_rect(state: &MacWindowState) -> Option<Bounds<Pixels>> {
    if state.player_chrome.buttons_hidden {
        return None;
    }
    let view = unsafe { &*state.native_view.as_ptr().cast::<NSView>() };
    let buttons = state.traffic_light_buttons()?;
    let mut bounds: Option<Bounds<Pixels>> = None;
    for button in [buttons.close, buttons.minimize, buttons.zoom] {
        if button.isHiddenOrHasHiddenAncestor()
            || !button
                .window()
                .is_some_and(|w| std::ptr::eq(&*w, state.native_window()))
        {
            continue;
        }
        // With clipsToBounds disabled, visibleRect may extend across the window.
        let visible = NSIntersectionRect(button.bounds(), button.visibleRect());
        if visible.is_empty() {
            continue;
        }
        let rect = button.convertRect_toView(visible, Some(view));
        let y = if view.isFlipped() {
            rect.origin.y
        } else {
            view.bounds().size.height - rect.origin.y - rect.size.height
        };
        let b = Bounds::new(
            point(px(rect.origin.x as f32), px(y as f32)),
            size(px(rect.size.width as f32), px(rect.size.height as f32)),
        );
        bounds = Some(bounds.map_or(b, |prior| prior.union(&b)));
    }
    bounds
}

fn new_panel(state: &Rc<Mutex<MacWindowState>>, source: &NSWindow) -> Retained<NSWindow> {
    // SAFETY: our registered NSPanel subclass inherits the GPUI delegate and window-state ivar.
    // AppKit assigns nonactivating keyboard focus when initializing the panel with this mask.
    unsafe {
        let allocated: *mut AnyObject = msg_send![WORKSPACE_PANEL_CLASS, alloc];
        let raw: *mut AnyObject = msg_send![allocated,
            initWithContentRect: source.contentRectForFrameRect(source.frame()),
            styleMask: source.styleMask() | NSWindowStyleMask::NonactivatingPanel,
            backing: NSBackingStoreType::Buffered, defer: Bool::NO, screen: source.screen().as_deref()
        ];
        let panel = Retained::from_raw(raw.cast::<NSWindow>()).expect("AppKit workspace panel");
        (*raw)
            .class()
            .instance_variable(WINDOW_STATE_IVAR)
            .unwrap()
            .load_ptr::<*mut c_void>(&*raw)
            .write(Rc::into_raw(state.clone()).cast_mut().cast());
        panel.setReleasedWhenClosed(false);
        panel.setHidesOnDeactivate(false);
        register_drag_types(&panel);
        panel
    }
}

fn copy_window_settings(source: &NSWindow, target: &NSWindow, is_panel: bool, level: NSInteger) {
    let mut style = source.styleMask();
    style.remove(NSWindowStyleMask::FullScreen);
    style.set(NSWindowStyleMask::NonactivatingPanel, is_panel);
    target.setStyleMask(style);
    target.setTitle(&source.title());
    target.setTitleVisibility(source.titleVisibility());
    target.setTitlebarAppearsTransparent(source.titlebarAppearsTransparent());
    target.setDocumentEdited(source.isDocumentEdited());
    target.setAppearance(source.appearance().as_deref());
    target.setMovable(source.isMovable());
    target.setMovableByWindowBackground(source.isMovableByWindowBackground());
    target.setAcceptsMouseMovedEvents(source.acceptsMouseMovedEvents());
    target.setIgnoresMouseEvents(source.ignoresMouseEvents());
    target.setOpaque(source.isOpaque());
    target.setBackgroundColor(Some(&source.backgroundColor()));
    target.setHasShadow(source.hasShadow());
    target.setAlphaValue(source.alphaValue());
    target.setLevel(level);
    target.setCollectionBehavior(source.collectionBehavior());
    target.setContentMaxSize(source.contentMaxSize());
    target.setContentMinSize(source.contentMinSize());
    let aspect = source.contentAspectRatio();
    if aspect.width > 0. && aspect.height > 0. {
        target.setContentAspectRatio(aspect);
    } else {
        target.setContentResizeIncrements(source.contentResizeIncrements());
    }
    target.setSharingType(source.sharingType());
    if let (Some(old), Some(new)) = (
        source.standardWindowButton(NSWindowButton::ZoomButton),
        target.standardWindowButton(NSWindowButton::ZoomButton),
    ) {
        new.setEnabled(old.isEnabled());
    }
    target.setFrame_display(source.frame(), false);
}

/// AppKit may not have restored every attached child's visibility yet when the owner is shown.
/// Remember which children went away with it. An explicit orderOut detaches a child, so it
/// will no longer be in the owner's childWindows when a subsequent swap transfers them.
pub(super) fn will_hide(state: &Rc<Mutex<MacWindowState>>) {
    let mut s = state.lock();
    let window = s.native_window();
    if s.player_chrome.windowed_level.is_some() && window.isVisible() && !window.isMiniaturized() {
        s.player_chrome.shown_with_owner = window
            .childWindows()
            .iter()
            .flat_map(|list| list.iter())
            .filter(|child| child.isVisible() && !child.isMiniaturized())
            .map(|child| objc2::rc::Weak::from_retained(&child))
            .collect();
    }
}

/// A GPUI task can reveal the window between AppKit events. Finish the deferred swap before
/// reporting a successful show, even when no further NSApplicationDidUpdate notification arrives.
pub(super) fn did_show(state: &Rc<Mutex<MacWindowState>>) {
    let pending = state.lock().player_chrome.swap_on_show;
    if pending {
        sync_panel(state);
    }
    let mut s = state.lock();
    if !s.player_chrome.swap_on_show {
        s.player_chrome.shown_with_owner.clear();
    }
}

pub(super) fn sync_panel(state: &Rc<Mutex<MacWindowState>>) {
    let (source_ptr, enter, level, other, shown_with_owner) = {
        let mut s = state.lock();
        let Some(level) = s.player_chrome.windowed_level else {
            return;
        };
        let w = s.native_window();
        let enter = s.spaces_before_override.is_some()
            && s.player_chrome.windowed_behavior.is_none()
            && level == NSFloatingWindowLevel;
        if s.player_chrome.fullscreen
            || s.player_chrome.switching_panel
            || !s.owns_host()
            || w.attachedSheet().is_some()
        {
            return;
        }
        if is_workspace_panel(unsafe { &*s.native_window }) == enter {
            s.player_chrome.swap_on_show = false;
            if s.player_chrome.hidden_children.is_empty() {
                s.player_chrome.stop_observing();
            }
            return;
        }
        // AppKit restores an ordered-out parent's attached children together with it. Swapping
        // the hidden group would lose which children are meant to be shown with their parent.
        if (!w.isVisible() || w.isMiniaturized()) && w.childWindows().is_some_and(|c| !c.is_empty())
        {
            s.player_chrome.swap_on_show = true;
            s.player_chrome.watch_visibility(state);
            return;
        }
        s.player_chrome.swap_on_show = false;
        s.player_chrome.switching_panel = true;
        (
            s.native_window,
            enter,
            level,
            s.player_chrome.parked.take(),
            mem::take(&mut s.player_chrome.shown_with_owner),
        )
    };

    // SAFETY: MacWindow owns one +1 reference to its active window. Move that reference to
    // parked and transfer the other +1 to MacWindow. Both native objects stay live until close.
    let source = unsafe { Retained::from_raw(source_ptr.cast::<NSWindow>()).unwrap() };
    let target = other.unwrap_or_else(|| new_panel(state, &source));
    let content = source.contentView().expect("GPUI window content view");
    let responder = source.firstResponder();
    let key = source.isKeyWindow();
    let visible = source.isVisible();
    let children = source
        .childWindows()
        .map(|list| list.to_vec())
        .unwrap_or_default();
    let key_child = children.iter().find(|child| child.isKeyWindow()).cloned();
    let target_ptr = Retained::as_ptr(&target).cast_mut().cast::<AnyObject>();
    source.setDelegate(None);
    copy_window_settings(&source, &target, enter, level);
    {
        let mut s = state.lock();
        s.restore_traffic_light();
        s.native_window = target_ptr;
        s.own_window = target_ptr;
        s.traffic_light_frames = None;
    }
    source.setContentView(None);
    target.setContentView(Some(&content));
    unsafe {
        let _: () = msg_send![target_ptr, setDelegate: target_ptr];
    }
    let moved_responder = responder.as_deref().filter(|r| unsafe {
        let is_view: bool = msg_send![*r, isKindOfClass: class!(NSView)];
        is_view && {
            let owner: *mut AnyObject = msg_send![*r, window];
            owner == target_ptr
        }
    });
    let input_view = state.lock().native_view;
    let fallback = unsafe { &*input_view.as_ptr().cast::<NSView>() };
    target.makeFirstResponder(Some(moved_responder.unwrap_or(fallback)));
    if visible {
        target.orderWindow_relativeTo(NSWindowOrderingMode::Above, source.windowNumber());
        if key {
            target.makeKeyWindow();
        }
    }
    // Ordering out the old parent also hides its children. Transfer them while their
    // visibility, screen position and key status still describe the live window.
    let hidden = transfer_children(&source, &target, children, &shown_with_owner);
    source.orderOut(None);
    if let Some(child) = key_child {
        child.makeKeyWindow();
    }
    let _owned_by_mac_window = Retained::into_raw(target);
    let mut s = state.lock();
    s.player_chrome.parked = Some(source);
    s.player_chrome.switching_panel = false;
    if !hidden.is_empty() {
        s.player_chrome.hidden_children.extend(hidden);
        s.player_chrome.watch_visibility(state);
    }
    drop(s);
    settle_traffic_lights(state);
}

fn transfer_children(
    source: &NSWindow,
    target: &NSWindow,
    mut children: Vec<Retained<NSWindow>>,
    shown_with_owner: &[objc2::rc::Weak<NSWindow>],
) -> Vec<objc2::rc::Weak<NSWindow>> {
    let mut hidden = Vec::new();
    if children.is_empty() {
        return hidden;
    }
    let numbers = NSWindow::windowNumbersWithOptions(
        objc2_app_kit::NSWindowNumberListOptions::empty(),
        MainThreadMarker::new().unwrap(),
    );
    let rank = |w: &NSWindow| {
        numbers.as_ref().and_then(|list| {
            list.iter()
                .position(|n| n.integerValue() == w.windowNumber())
        })
    };
    let parent_rank = rank(source);
    children.sort_by_cached_key(|child| std::cmp::Reverse(rank(child)));
    let mut above = target.windowNumber();
    for child in children {
        let below = rank(&child)
            .zip(parent_rank)
            .is_some_and(|(child, parent)| child > parent);
        let order = if below {
            NSWindowOrderingMode::Below
        } else {
            NSWindowOrderingMode::Above
        };
        let comes_back_with_owner = shown_with_owner
            .iter()
            .any(|known| known.load().is_some_and(|known| ptr::eq(&*known, &*child)));
        if !child.isVisible() && !comes_back_with_owner {
            // addChildWindow orders its argument. Preserve a separately hidden child's intent
            // through both swaps, and attach it to the then-active window when it is shown.
            source.removeChildWindow(&child);
            hidden.push(objc2::rc::Weak::from_retained(&child));
            continue;
        }
        let frame = child.frame();
        let level = attached_level(&child, target.level());
        source.removeChildWindow(&child);
        // SAFETY: this live child has just been detached from its old parent.
        unsafe {
            target.addChildWindow_ordered(&child, order);
        }
        set_level(&child, level);
        child.setFrameOrigin(frame.origin);
        child.orderWindow_relativeTo(order, if below { target.windowNumber() } else { above });
        if !below {
            above = child.windowNumber();
        }
    }
    hidden
}

fn attached_level(child: &NSWindow, parent_level: NSInteger) -> NSInteger {
    let raw = ptr::from_ref(child).cast_mut().cast::<AnyObject>();
    // SAFETY: only our native window classes carry the GPUI state ivar.
    unsafe {
        if is_gpui_window(raw)
            && let Some(state) = window_state_if_set(&*raw)
            && let Some(floor) = state.lock().player_chrome.child_level_floor
        {
            return floor.max(parent_level);
        }
    }
    child.level()
}

pub(super) fn set_level(window: &NSWindow, level: NSInteger) {
    if window.level() == level {
        return;
    }
    // Capture independent native levels before changing the parent's AppKit ordering.
    let children: Vec<_> = window
        .childWindows()
        .iter()
        .flat_map(|list| list.iter())
        .map(|child| {
            let next = attached_level(&child, level);
            (child, next)
        })
        .collect();
    window.setLevel(level);
    for (child, next) in children {
        set_level(&child, next);
    }
}

pub(super) fn toggle_fullscreen(state: &Rc<Mutex<MacWindowState>>, fade: bool) {
    let state = state.clone();
    let executor = state.lock().foreground_executor.clone();
    executor
        .spawn(async move {
            {
                let mut s = state.lock();
                if s.closed.load(Ordering::Acquire) {
                    return;
                }
                if is_workspace_panel(unsafe { &*s.native_window }) {
                    s.player_chrome.windowed_behavior =
                        Some(s.native_window().collectionBehavior());
                }
            }
            sync_panel(&state);
            let (raw, behavior) = {
                let s = state.lock();
                (s.native_window, s.player_chrome.windowed_behavior)
            };
            let window = unsafe { &*raw.cast::<NSWindow>() };
            if let Some(behavior) = behavior {
                let auxiliary = NSWindowCollectionBehavior::CanJoinAllSpaces
                    | NSWindowCollectionBehavior::FullScreenAuxiliary
                    | NSWindowCollectionBehavior::FullScreenNone;
                window.setCollectionBehavior(
                    (behavior & !auxiliary) | NSWindowCollectionBehavior::FullScreenPrimary,
                );
            }
            if let Some(content) = window.contentView().filter(|_| fade) {
                let cover = NSView::initWithFrame(
                    NSView::alloc(MainThreadMarker::new().unwrap()),
                    content.bounds(),
                );
                cover.setAutoresizingMask(
                    NSAutoresizingMaskOptions::ViewWidthSizable
                        | NSAutoresizingMaskOptions::ViewHeightSizable,
                );
                cover.setWantsLayer(true);
                unsafe {
                    let layer: *mut AnyObject = msg_send![&*cover, layer];
                    let _: () =
                        msg_send![layer, setBackgroundColor: &*NSColor::blackColor().CGColor()];
                }
                content.addSubview(&cover);
                state.lock().player_chrome.cover = Some(cover);
                window.displayIfNeeded();
                unsafe {
                    let _: () = msg_send![class!(CATransaction), flush];
                }
            }
            unsafe {
                let _: () = msg_send![raw, toggleFullScreen: ptr::null_mut::<AnyObject>()];
            }
        })
        .detach();
}

pub(super) fn finish_fullscreen(state: &Rc<Mutex<MacWindowState>>, fullscreen: bool) {
    let (cover, executor) = {
        let mut s = state.lock();
        s.player_chrome.fullscreen = fullscreen;
        if s.player_chrome.button_opacity.is_some() {
            show_buttons(&s, !s.player_chrome.buttons_hidden);
        }
        (s.player_chrome.cover.take(), s.foreground_executor.clone())
    };
    if let Some(cover) = cover {
        NSAnimationContext::runAnimationGroup_completionHandler(
            &RcBlock::new(|context: NonNull<NSAnimationContext>| unsafe {
                context.as_ref().setDuration(0.15);
                let animator: *mut AnyObject = msg_send![&*cover, animator];
                let _: () = msg_send![animator, setAlphaValue: 0f64];
            }),
            Some(&RcBlock::new({
                let cover = cover.clone();
                move || cover.removeFromSuperview()
            })),
        );
    }
    if fullscreen {
        return;
    }
    // Restore the window after AppKit's delegate returns. Its style and level can still
    // describe the fullscreen Space while didExitFullScreen is being delivered.
    let weak = Rc::downgrade(state);
    executor
        .spawn(async move {
            let Some(state) = weak.upgrade() else { return };
            let (raw, behavior, level) = {
                let mut s = state.lock();
                if s.closed.load(Ordering::Acquire) || s.player_chrome.fullscreen {
                    return;
                }
                (
                    s.native_window,
                    s.player_chrome.windowed_behavior.take(),
                    s.player_chrome.windowed_level,
                )
            };
            let window = unsafe { &*raw.cast::<NSWindow>() };
            if let Some(behavior) = behavior {
                window.setCollectionBehavior(behavior);
            }
            if let Some(level) = level {
                set_level(window, level);
            }
            sync_panel(&state);
        })
        .detach();
}
