#[cfg(feature = "profiler")]
use crate::DebugFrameOverlayMode;
#[cfg(any(feature = "inspector", debug_assertions))]
use crate::Inspector;
use crate::PathHash;
#[cfg(feature = "profiler")]
use crate::profiler;
use crate::subscription::SingleSubscriberSet;
use crate::taffy::TaffyLayoutEngine;
use crate::{
    Action, AnyDrag, AnyElement, AnyImageCache, AnyTooltip, AnyView, App, AppContext, Arena, Asset,
    AsyncWindowContext, AtlasKey, AtlasStats, AtlasTextureKind, AtlasTile, AvailableSpace,
    BackdropBlurRect, Background, BorderStyle, Bounds, BoxShadow, Capslock, Context, CornerShape,
    CornerShapes, Corners, CursorHideMode, CursorStyle, Decorations, DevicePixels,
    DispatchActionListener, DispatchNodeId, DispatchTree, DisplayId, Edges, Effect, EffectQuad,
    EffectSpec, Entity, EntityId, EventEmitter, FileDropEvent, FontId, Global, GlobalElementId,
    GlyphId, GlyphShadowParams, GpuSpecs, GpuTextureHandle, HdrOutput, Hsla, InputHandler,
    InputPreference, IsZero, KeyBinding, KeyContext, KeyDownEvent, KeyEvent, Keystroke,
    KeystrokeEvent, LayoutId, LineLayoutIndex, Modifiers, ModifiersChangedEvent, MonochromeSprite,
    MouseButton, MouseEvent, MouseMoveEvent, MouseUpEvent, PaintedPath, Path, Pixels,
    PlatformAtlas, PlatformDisplay, PlatformInput, PlatformInputHandler, PlatformWindow, Point,
    PolychromeSprite, Priority, PromptButton, PromptLevel, Quad, Render, RenderGlyphParams,
    RenderImage, RenderImageParams, RenderSvgParams, Replay, ResizeEdge, SMOOTH_SVG_SCALE_FACTOR,
    ScaledPixels, Scene, Shadow, SharedString, Size, SpriteAnimation, SpriteAnimationId,
    StrikethroughStyle, Style, SubpixelSprite, Subscription, SystemWindowTab,
    SystemWindowTabController, TabStopMap, Task, TextInputConfiguration, TextInputStateChange,
    TextRenderingMode, TextStyle, TextStyleRefinement, ThermalState, TileSource, TileWrite,
    TransformationMatrix, Underline, UnderlineStyle, WindowAppearance, WindowBackgroundAppearance,
    WindowBounds, WindowControls, WindowDecorations, WindowInsets, WindowOptions, WindowParams,
    WindowTextSystem, WindowVisibility, blur_glyph_coverage, point, prelude::*, px, rems, size,
    transparent_black,
};

use crate::gestures::{GestureTuning, RecognizedTouchGesture, TouchGestureRecognizer};
use crate::interactive::TouchEvent;
use crate::util::impl_deref;
use anyhow::{Context as _, Result, anyhow};
use collections::{FxHashMap, FxHashSet};
use futures::channel::oneshot;
use gpui_util::post_inc;
use gpui_util::{ResultExt, measure};
use itertools::FoldWhile::{Continue, Done};
use itertools::Itertools;
#[cfg(any(target_os = "macos", target_os = "ios"))]
use objc2_core_foundation::CFRetained;
#[cfg(any(target_os = "macos", target_os = "ios"))]
use objc2_core_video::CVPixelBuffer;
use parking_lot::{RwLock, RwLockUpgradableReadGuard};
use raw_window_handle::{HandleError, HasDisplayHandle, HasWindowHandle};
use refineable::Refineable;
use scheduler::Instant;
use slotmap::SlotMap;
use smallvec::SmallVec;
use std::{
    any::{Any, TypeId},
    borrow::Cow,
    cell::{Cell, RefCell},
    cmp,
    fmt::{Debug, Display},
    hash::{Hash, Hasher},
    marker::PhantomData,
    mem,
    ops::{Add, Div, Range, Sub},
    rc::Rc,
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
    },
    thread::AccessError,
    time::Duration,
};
use uuid::Uuid;

pub(crate) mod a11y;
mod native_view;
mod prompts;

pub use a11y::A11ySubtreeBuilder;
use native_view::NativeViewState;
pub use native_view::{NativeView, NativeViewId};

use self::a11y::A11y;
#[cfg(not(target_family = "wasm"))]
use self::a11y::ROOT_NODE_ID;
use crate::util::{
    atomic_incr_if_not_zero, ceil_to_device_pixel, floor_to_device_pixel, round_half_toward_zero,
    round_half_toward_zero_f64, round_stroke_to_device_pixel, round_to_device_pixel,
};
pub use prompts::*;

/// Default window size used when no explicit size is provided.
pub const DEFAULT_WINDOW_SIZE: Size<Pixels> = size(px(1536.), px(1095.));

/// One page frame handed to the platform by a window.
pub struct VnSubmittedFrame<'a> {
    /// The window's page-frame number, starting at one.
    pub sequence: u64,
    /// The platform's target display time for this frame, in monotonic nanoseconds.
    pub target_present_at: Option<u64>,
    /// (Underlay key, picture frame) for each picture composited by the submitted draw.
    pub pictures: &'a [(u64, u64)],
}

/// A 6:5 aspect ratio minimum window size to be used for functional,
/// additional-to-main-Zed windows, like the settings and rules library windows.
pub const DEFAULT_ADDITIONAL_WINDOW_SIZE: Size<Pixels> = Size {
    width: Pixels(900.),
    height: Pixels(750.),
};

/// Represents the two different phases when dispatching events.
#[derive(Default, Copy, Clone, Debug, Eq, PartialEq)]
pub enum DispatchPhase {
    /// After the capture phase comes the bubble phase, in which mouse event listeners are
    /// invoked front to back and keyboard event listeners are invoked from the focused element
    /// to the root of the element tree. This is the phase you'll most commonly want to use when
    /// registering event listeners.
    #[default]
    Bubble,
    /// During the initial capture phase, mouse event listeners are invoked back to front, and keyboard
    /// listeners are invoked from the root of the tree downward toward the focused element. This phase
    /// is used for special purposes such as clearing the "pressed" state for click events. If
    /// you stop event propagation during this phase, you need to know what you're doing. Handlers
    /// outside of the immediate region may rely on detecting non-local events during this phase.
    Capture,
}

impl DispatchPhase {
    /// Returns true if this represents the "bubble" phase.
    #[inline]
    pub fn bubble(self) -> bool {
        self == DispatchPhase::Bubble
    }

    /// Returns true if this represents the "capture" phase.
    #[inline]
    pub fn capture(self) -> bool {
        self == DispatchPhase::Capture
    }
}

struct WindowInvalidatorInner {
    #[cfg(feature = "profiler")]
    pub window_id: WindowId,
    pub dirty: bool,
    pub draw_phase: DrawPhase,
    pub dirty_views: FxHashSet<EntityId>,
    pub update_count: usize,
    #[cfg(feature = "profiler")]
    pub frame_dirty: FrameDirtyAccumulator,
    pub platform_waker: Option<Rc<dyn Fn()>>,
}

/// Per-frame invalidation bookkeeping, drained at draw time and emitted to the
/// frame profiler. Tracks when the current frame first became dirty and how
/// many invalidations were coalesced into it, whenever the profiler is
/// compiled in. Retention of the resulting per-frame records is what
/// `profiler::trace_enabled()` controls, not this measurement.
#[cfg(feature = "profiler")]
#[derive(Default)]
struct FrameDirtyAccumulator {
    dirty_at: Option<Instant>,
    invalidations: u64,
}

#[derive(Clone)]
pub(crate) struct WindowInvalidator {
    inner: Rc<RefCell<WindowInvalidatorInner>>,
}

impl WindowInvalidator {
    pub fn new(#[allow(unused_variables)] window_id: WindowId) -> Self {
        WindowInvalidator {
            inner: Rc::new(RefCell::new(WindowInvalidatorInner {
                #[cfg(feature = "profiler")]
                window_id,
                dirty: true,
                draw_phase: DrawPhase::None,
                dirty_views: FxHashSet::default(),
                update_count: 0,
                #[cfg(feature = "profiler")]
                frame_dirty: FrameDirtyAccumulator::default(),
                platform_waker: None,
            })),
        }
    }

    pub fn invalidate_view(&self, entity: EntityId, cx: &mut App) -> bool {
        let mut inner = self.inner.borrow_mut();
        inner.update_count += 1;
        inner.dirty_views.insert(entity);
        if inner.draw_phase == DrawPhase::None {
            #[cfg(feature = "profiler")]
            let dirty_at = Self::record_frame_dirty(&mut inner);
            let became_dirty = !inner.dirty;
            inner.dirty = true;
            let waker = became_dirty.then(|| inner.platform_waker.clone()).flatten();
            #[cfg(feature = "profiler")]
            let window_id = inner.window_id;
            drop(inner);
            #[cfg(feature = "profiler")]
            if became_dirty {
                profiler::journal::record_frame_pending(window_id, dirty_at);
            }
            cx.push_effect(Effect::Notify { emitter: entity });
            if let Some(waker) = waker {
                waker();
            }
            true
        } else {
            false
        }
    }

    pub fn is_dirty(&self) -> bool {
        self.inner.borrow().dirty
    }

    pub fn set_dirty(&self, dirty: bool) {
        let mut inner = self.inner.borrow_mut();
        let became_dirty = dirty && !inner.dirty;
        inner.dirty = dirty;
        if dirty {
            inner.update_count += 1;
        }
        #[cfg(feature = "profiler")]
        let dirty_at = dirty.then(|| Self::record_frame_dirty(&mut inner));
        let waker = became_dirty.then(|| inner.platform_waker.clone()).flatten();
        #[cfg(feature = "profiler")]
        let window_id = inner.window_id;
        drop(inner);
        #[cfg(feature = "profiler")]
        if became_dirty && let Some(dirty_at) = dirty_at {
            profiler::journal::record_frame_pending(window_id, dirty_at);
        }
        if let Some(waker) = waker {
            waker();
        }
    }

    pub fn set_platform_waker(&self, waker: Option<Rc<dyn Fn()>>) {
        let mut inner = self.inner.borrow_mut();
        inner.platform_waker = waker;
        let waker = inner.dirty.then(|| inner.platform_waker.clone()).flatten();
        drop(inner);
        if let Some(waker) = waker {
            waker();
        }
    }

    /// Wakes the platform's frame-request source so a frame request is
    /// delivered even if the platform stops requesting frames for idle
    /// windows. No-op on platforms without a frame waker.
    pub fn wake_platform(&self) {
        let waker = self.inner.borrow().platform_waker.clone();
        if let Some(waker) = waker {
            waker();
        }
    }

    pub fn set_phase(&self, phase: DrawPhase) {
        self.inner.borrow_mut().draw_phase = phase
    }

    pub fn update_count(&self) -> usize {
        self.inner.borrow().update_count
    }

    #[cfg(feature = "profiler")]
    fn record_frame_dirty(inner: &mut WindowInvalidatorInner) -> Instant {
        let dirty_at = *inner.frame_dirty.dirty_at.get_or_insert_with(Instant::now);
        inner.frame_dirty.invalidations += 1;
        dirty_at
    }

    #[cfg(feature = "profiler")]
    fn take_frame_dirty(&self) -> FrameDirtyAccumulator {
        mem::take(&mut self.inner.borrow_mut().frame_dirty)
    }

    pub fn take_views(&self) -> FxHashSet<EntityId> {
        mem::take(&mut self.inner.borrow_mut().dirty_views)
    }

    pub fn replace_views(&self, views: FxHashSet<EntityId>) {
        self.inner.borrow_mut().dirty_views = views;
    }

    pub fn not_drawing(&self) -> bool {
        self.inner.borrow().draw_phase == DrawPhase::None
    }

    /// vue-native fork: whether the window is in its paint phase.
    pub fn is_painting(&self) -> bool {
        self.inner.borrow().draw_phase == DrawPhase::Paint
    }

    #[track_caller]
    pub fn debug_assert_paint(&self) {
        debug_assert!(
            matches!(self.inner.borrow().draw_phase, DrawPhase::Paint),
            "this method can only be called during paint"
        );
    }

    #[track_caller]
    pub fn debug_assert_prepaint(&self) {
        debug_assert!(
            matches!(self.inner.borrow().draw_phase, DrawPhase::Prepaint),
            "this method can only be called during request_layout, or prepaint"
        );
    }

    #[track_caller]
    pub fn debug_assert_paint_or_prepaint(&self) {
        debug_assert!(
            matches!(
                self.inner.borrow().draw_phase,
                DrawPhase::Paint | DrawPhase::Prepaint
            ),
            "this method can only be called during request_layout, prepaint, or paint"
        );
    }
}

type AnyObserver = Box<dyn FnMut(&mut Window, &mut App) -> bool + 'static>;

pub(crate) type AnyWindowFocusListener =
    Box<dyn FnMut(&WindowFocusEvent, &mut Window, &mut App) -> bool + 'static>;

pub(crate) struct WindowFocusEvent {
    pub(crate) previous_focus_path: SmallVec<[FocusId; 8]>,
    pub(crate) current_focus_path: SmallVec<[FocusId; 8]>,
}

impl WindowFocusEvent {
    pub fn is_focus_in(&self, focus_id: FocusId) -> bool {
        !self.previous_focus_path.contains(&focus_id) && self.current_focus_path.contains(&focus_id)
    }

    pub fn is_focus_out(&self, focus_id: FocusId) -> bool {
        self.previous_focus_path.contains(&focus_id) && !self.current_focus_path.contains(&focus_id)
    }
}

/// This is provided when subscribing for `Context::on_focus_out` events.
pub struct FocusOutEvent {
    /// A weak focus handle representing what was blurred.
    pub blurred: WeakFocusHandle,
}

slotmap::new_key_type! {
    /// A globally unique identifier for a focusable element.
    pub struct FocusId;
}

thread_local! {
    /// Fallback arena used when no app-specific arena is active.
    /// In production, each window draw sets CURRENT_ELEMENT_ARENA to the app's arena.
    pub(crate) static ELEMENT_ARENA: RefCell<Arena> = RefCell::new(Arena::new(1024 * 1024));

    /// Points to the current App's element arena during draw operations.
    /// This allows multiple test Apps to have isolated arenas, preventing
    /// cross-session corruption when the scheduler interleaves their tasks.
    static CURRENT_ELEMENT_ARENA: Cell<Option<*const RefCell<Arena>>> = const { Cell::new(None) };
}

/// Whether a window draw is currently in progress on this thread.
///
/// This holds exactly while an `ElementArenaScope` is active: nested scopes
/// restore the previous (still set) arena pointer, so `CURRENT_ELEMENT_ARENA`
/// is `Some` from the outermost draw's start to its end.
///
/// The `on_request_frame` callback uses this to defer draw requests that
/// arrive re-entrantly while a draw is already on the stack (e.g. via nested
/// message pumping in the Windows window procedure), instead of running a
/// nested draw or panicking on the already-borrowed App.
pub(crate) fn draw_in_progress() -> bool {
    CURRENT_ELEMENT_ARENA.with(|current| current.get().is_some())
}

/// A frame's callbacks or draw can close its window, leaving nothing to present or schedule.
fn window_closed(cx: &crate::AsyncApp, id: WindowId) -> bool {
    cx.app
        .upgrade()
        .is_some_and(|app| !app.is_borrowed() && !app.borrow().windows.contains_key(id))
}

/// vue-native fork: how a window's frame request went, for an embedder's frame meter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameOutcome {
    /// The window was drawn and presented.
    Drew,
    /// Next-frame callbacks ran (or a present), with nothing to redraw.
    NoDraw,
    /// Held back by the frame-rate limit: an inactive window, low power or thermal state.
    Throttled,
}

/// One frame request: `started..ended` is the time it took on this thread.
#[derive(Clone, Copy, Debug)]
pub struct FrameWork {
    /// The window whose frame this was.
    pub window_id: WindowId,
    /// When the request began.
    pub started: Instant,
    /// When it finished, presented or not.
    pub ended: Instant,
    /// What the request did.
    pub outcome: FrameOutcome,
}

static FRAME_OBSERVER: std::sync::OnceLock<fn(FrameWork)> = std::sync::OnceLock::new();

/// vue-native fork: `observer` hears about every frame request that did work or was throttled.
/// The first call wins.
pub fn observe_frames(observer: fn(FrameWork)) {
    let _ = FRAME_OBSERVER.set(observer);
}

fn report_frame(window_id: WindowId, started: Instant, outcome: FrameOutcome) {
    if let Some(observer) = FRAME_OBSERVER.get() {
        observer(FrameWork {
            window_id,
            started,
            ended: Instant::now(),
            outcome,
        });
    }
}

/// Allocates an element in the current arena. Uses the app-specific arena if one
/// is active (during draw), otherwise falls back to the thread-local ELEMENT_ARENA.
#[inline(always)]
pub(crate) fn with_element_arena<R>(callback: impl FnOnce(&mut Arena) -> R) -> R {
    let mut callback = Some(callback);
    let mut result = None;
    let access = with_element_arena_erased(&mut |arena| {
        result = Some(callback.take().expect("arena callback runs once")(arena));
    });
    drop(callback);
    access.expect("cannot access a Thread Local Storage value during or after destruction");
    result.expect("arena callback produces a result")
}

/// Scope guard that sets CURRENT_ELEMENT_ARENA for the duration of a draw
/// operation and tracks the arena's scope depth, so that a nested draw's
/// `ArenaClearNeeded::clear` is deferred rather than freeing memory the outer
/// draw still references (see `Arena::clear`).
///
/// Call [`ElementArenaScope::exit`] with the same arena that was entered to
/// obtain the [`ArenaClearNeeded`] token the draw now owes; requiring `exit`
/// makes it impossible to request a clear before the scope has ended. The
/// scope's teardown — restoring the thread-local and balancing `begin_scope`
/// with `end_scope` — happens in `Drop`, so the arena's scope depth stays
/// balanced on every path, including when a panic unwinds a draw before `exit`
/// is reached. (If teardown lived only in `exit`, such a panic would leave the
/// scope depth permanently elevated and defer every future clear, leaking
/// memory unboundedly.)
pub(crate) struct ElementArenaScope {
    /// The entered arena: compared against the argument in `exit`, and
    /// dereferenced in `Drop` to end its scope (see the SAFETY note there).
    entered: *const RefCell<Arena>,
    previous: Option<*const RefCell<Arena>>,
    exited: bool,
}

impl ElementArenaScope {
    /// Enter a scope where element allocations use the given arena.
    pub(crate) fn enter(arena: &RefCell<Arena>) -> Self {
        arena.borrow_mut().begin_scope();
        let previous = CURRENT_ELEMENT_ARENA.with(|current| {
            let prev = current.get();
            current.set(Some(arena as *const RefCell<Arena>));
            prev
        });
        Self {
            entered: arena as *const RefCell<Arena>,
            previous,
            exited: false,
        }
    }

    /// End the scope: restores the previously-current arena and ends the
    /// arena's clear-deferral scope. Returns the token for the arena clear the
    /// draw now owes; producing it here makes it impossible to request a clear
    /// before the scope has ended (which would be silently deferred forever).
    ///
    /// Panics if passed a different arena than was entered: ending the scope
    /// of the wrong arena would unbalance two arenas' scope depths, allowing
    /// one of them to clear while a draw still references its memory.
    pub(crate) fn exit(mut self, arena: &RefCell<Arena>) -> ArenaClearNeeded {
        assert!(
            std::ptr::eq(self.entered, arena),
            "ElementArenaScope::exit called with a different arena than was entered"
        );
        self.exited = true;
        // Teardown (restoring the thread-local and ending the arena's
        // clear-deferral scope) runs in `Drop`, which fires both here — `self`
        // is dropped as `exit` returns, before the token reaches the caller —
        // and when a panic unwinds the draw before `exit` is reached.
        ArenaClearNeeded::new(arena)
    }
}

impl Drop for ElementArenaScope {
    fn drop(&mut self) {
        // Teardown lives here (rather than in `exit`) so it runs exactly once on
        // every path: `exit` consumes and drops the guard on the normal path,
        // and unwinding drops it on the panic path. Balancing `begin_scope` here
        // keeps the arena's scope depth correct even when a draw panics; if this
        // only happened in `exit`, a panic between `enter` and `exit` would leave
        // the depth elevated and defer every future clear.
        CURRENT_ELEMENT_ARENA.with(|current| {
            current.set(self.previous);
        });
        // SAFETY: `entered` came from a `&RefCell<Arena>` in `enter`, and the
        // arena (owned by the `App` being drawn) outlives this guard on both the
        // normal and unwinding paths, since the guard is a local of the draw.
        unsafe { &*self.entered }.borrow_mut().end_scope();
        if !self.exited && !std::thread::panicking() {
            debug_assert!(false, "ElementArenaScope dropped without calling exit()");
            log::error!(
                "ElementArenaScope dropped without calling exit(); \
                 the arena clear for this draw was never requested"
            );
        }
    }
}

/// Returned when the element arena has been used and so must be cleared before the next draw.
#[must_use]
pub struct ArenaClearNeeded {
    /// Identity of the arena that was drawn into. Only ever compared against
    /// another pointer in `clear`; never dereferenced.
    arena: *const RefCell<Arena>,
}

impl ArenaClearNeeded {
    /// Create a new ArenaClearNeeded token for the App whose arena was drawn
    /// into. Private: the only way to obtain one is [`ElementArenaScope::exit`].
    fn new(arena: &RefCell<Arena>) -> Self {
        Self {
            arena: arena as *const RefCell<Arena>,
        }
    }

    /// Clear the element arena of the App the draw ran against. If an enclosing
    /// draw is still in progress (this draw was nested inside it), the clear is
    /// deferred to the enclosing draw's own `ArenaClearNeeded` so that its live
    /// allocations aren't freed.
    ///
    /// Panics if passed a different App than the draw ran against, since
    /// clearing another App's arena could free memory its draws still
    /// reference.
    pub fn clear(self, cx: &mut App) {
        assert!(
            std::ptr::eq(self.arena, &*cx.element_arena),
            "ArenaClearNeeded::clear called with a different App than the draw ran against"
        );
        RefCell::borrow_mut(&cx.element_arena).clear();
    }
}

#[derive(Default)]
pub(crate) struct FocusMap {
    pub(crate) handles: SlotMap<FocusId, FocusRef>,
    pub(crate) dropped_handles: Vec<FocusId>,
}

pub(crate) struct FocusRef {
    pub(crate) ref_count: AtomicUsize,
    pub(crate) tab_index: isize,
    pub(crate) tab_stop: bool,
}

impl FocusId {
    /// Obtains whether the element associated with this handle is currently focused.
    pub fn is_focused(&self, window: &Window) -> bool {
        window.focus == Some(*self)
    }

    /// Obtains whether the element associated with this handle contains the focused
    /// element or is itself focused.
    pub fn contains_focused(&self, window: &Window, cx: &App) -> bool {
        window
            .focused(cx)
            .is_some_and(|focused| self.contains(focused.id, window))
    }

    /// Obtains whether the element associated with this handle is contained within the
    /// focused element or is itself focused.
    pub fn within_focused(&self, window: &Window, cx: &App) -> bool {
        let focused = window.focused(cx);
        focused.is_some_and(|focused| focused.id.contains(*self, window))
    }

    /// Obtains whether this handle contains the given handle in the most recently rendered frame.
    pub(crate) fn contains(&self, other: Self, window: &Window) -> bool {
        window
            .rendered_frame
            .dispatch_tree
            .focus_contains(*self, other)
    }
}

/// A handle which can be used to track and manipulate the focused element in a window.
pub struct FocusHandle {
    pub(crate) id: FocusId,
    handles: Arc<RwLock<FocusMap>>,
    /// The index of this element in the tab order.
    pub tab_index: isize,
    /// Whether this element can be focused by tab navigation.
    pub tab_stop: bool,
}

impl std::fmt::Debug for FocusHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_fmt(format_args!("FocusHandle({:?})", self.id))
    }
}

impl FocusHandle {
    pub(crate) fn new(handles: &Arc<RwLock<FocusMap>>) -> Self {
        let id = handles.write().handles.insert(FocusRef {
            ref_count: AtomicUsize::new(1),
            tab_index: 0,
            tab_stop: false,
        });

        Self {
            id,
            tab_index: 0,
            tab_stop: false,
            handles: handles.clone(),
        }
    }

    pub(crate) fn for_id(id: FocusId, handles: &Arc<RwLock<FocusMap>>) -> Option<Self> {
        let lock = handles.read();
        let focus = lock.handles.get(id)?;
        if atomic_incr_if_not_zero(&focus.ref_count) == 0 {
            return None;
        }
        Some(Self {
            id,
            tab_index: focus.tab_index,
            tab_stop: focus.tab_stop,
            handles: handles.clone(),
        })
    }

    /// Sets the tab index of the element associated with this handle.
    pub fn tab_index(mut self, index: isize) -> Self {
        self.tab_index = index;
        if let Some(focus) = self.handles.write().handles.get_mut(self.id) {
            focus.tab_index = index;
        }
        self
    }

    /// Sets whether the element associated with this handle is a tab stop.
    ///
    /// When `false`, the element will not be included in the tab order.
    pub fn tab_stop(mut self, tab_stop: bool) -> Self {
        self.tab_stop = tab_stop;
        if let Some(focus) = self.handles.write().handles.get_mut(self.id) {
            focus.tab_stop = tab_stop;
        }
        self
    }

    /// Converts this focus handle into a weak variant, which does not prevent it from being released.
    pub fn downgrade(&self) -> WeakFocusHandle {
        WeakFocusHandle {
            id: self.id,
            handles: Arc::downgrade(&self.handles),
        }
    }

    /// Moves the focus to the element associated with this handle.
    pub fn focus(&self, window: &mut Window, cx: &mut App) {
        window.focus(self, cx)
    }

    /// Obtains whether the element associated with this handle is currently focused.
    pub fn is_focused(&self, window: &Window) -> bool {
        self.id.is_focused(window)
    }

    /// Obtains whether the element associated with this handle contains the focused
    /// element or is itself focused.
    pub fn contains_focused(&self, window: &Window, cx: &App) -> bool {
        self.id.contains_focused(window, cx)
    }

    /// Obtains whether the element associated with this handle is contained within the
    /// focused element or is itself focused.
    pub fn within_focused(&self, window: &Window, cx: &mut App) -> bool {
        self.id.within_focused(window, cx)
    }

    /// Obtains whether this handle contains the given handle in the most recently rendered frame.
    pub fn contains(&self, other: &Self, window: &Window) -> bool {
        self.id.contains(other.id, window)
    }

    /// Obtains whether the element associated with this handle is part of the most recently rendered frame.
    pub fn is_rendered(&self, window: &Window) -> bool {
        window
            .rendered_frame
            .dispatch_tree
            .focusable_node_id(self.id)
            .is_some()
    }

    /// Dispatch an action on the element that rendered this focus handle
    pub fn dispatch_action(&self, action: &dyn Action, window: &mut Window, cx: &mut App) {
        if let Some(node_id) = window
            .rendered_frame
            .dispatch_tree
            .focusable_node_id(self.id)
        {
            window.dispatch_action_on_node(node_id, action, cx)
        }
    }
}

impl Clone for FocusHandle {
    fn clone(&self) -> Self {
        Self::for_id(self.id, &self.handles).unwrap()
    }
}

impl PartialEq for FocusHandle {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for FocusHandle {}

impl Drop for FocusHandle {
    fn drop(&mut self) {
        let handles = self.handles.upgradable_read();
        let focus = handles.handles.get(self.id).expect("focus handle missing");
        let previous_count = focus.ref_count.fetch_sub(1, SeqCst);
        assert_ne!(previous_count, 0, "over-released focus handle");
        if previous_count == 1 {
            RwLockUpgradableReadGuard::upgrade(handles)
                .dropped_handles
                .push(self.id);
        }
    }
}

/// A weak reference to a focus handle.
#[derive(Clone, Debug)]
pub struct WeakFocusHandle {
    pub(crate) id: FocusId,
    pub(crate) handles: Weak<RwLock<FocusMap>>,
}

impl WeakFocusHandle {
    /// Attempts to upgrade the [WeakFocusHandle] to a [FocusHandle].
    pub fn upgrade(&self) -> Option<FocusHandle> {
        let handles = self.handles.upgrade()?;
        FocusHandle::for_id(self.id, &handles)
    }
}

impl PartialEq for WeakFocusHandle {
    fn eq(&self, other: &WeakFocusHandle) -> bool {
        self.id == other.id
    }
}

impl Eq for WeakFocusHandle {}

impl PartialEq<FocusHandle> for WeakFocusHandle {
    fn eq(&self, other: &FocusHandle) -> bool {
        self.id == other.id
    }
}

impl PartialEq<WeakFocusHandle> for FocusHandle {
    fn eq(&self, other: &WeakFocusHandle) -> bool {
        self.id == other.id
    }
}

/// Focusable allows users of your view to easily
/// focus it (using window.focus_view(cx, view))
pub trait Focusable: 'static {
    /// Returns the focus handle associated with this view.
    fn focus_handle(&self, cx: &App) -> FocusHandle;
}

impl<V: Focusable> Focusable for Entity<V> {
    fn focus_handle(&self, cx: &App) -> FocusHandle {
        self.read(cx).focus_handle(cx)
    }
}

/// ManagedView is a view (like a Modal, Popover, Menu, etc.)
/// where the lifecycle of the view is handled by another view.
pub trait ManagedView: Focusable + EventEmitter<DismissEvent> + Render {}

impl<M: Focusable + EventEmitter<DismissEvent> + Render> ManagedView for M {}

/// Emitted by implementers of [`ManagedView`] to indicate the view should be dismissed, such as when a view is presented as a modal.
pub struct DismissEvent;

type FrameCallback = Box<dyn FnOnce(&mut Window, &mut App)>;

pub(crate) type AnyMouseListener =
    Box<dyn FnMut(&dyn Any, DispatchPhase, &mut Window, &mut App) + 'static>;

#[derive(Clone)]
pub(crate) struct CursorStyleRequest {
    pub(crate) hitbox_id: Option<HitboxId>,
    pub(crate) style: CursorStyle,
}

#[derive(Default, Eq, PartialEq)]
pub(crate) struct HitTest {
    pub(crate) ids: SmallVec<[HitboxId; 8]>,
    pub(crate) hover_hitbox_count: usize,
}

/// A type of window control area that corresponds to the platform window.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WindowControlArea {
    /// An area that allows dragging of the platform window.
    Drag,
    /// An area that allows closing of the platform window.
    Close,
    /// An area that allows maximizing of the platform window.
    Max,
    /// An area that allows minimizing of the platform window.
    Min,
    /// An area that is explicitly NOT a window control: ordinary client
    /// content, even when an ancestor declared [`WindowControlArea::Drag`].
    ///
    /// This is what makes CSS `window-drag: none` (`-webkit-app-region:
    /// no-drag`) expressible: without a positive "not a control" answer, a
    /// descendant can only opt out of an ancestor's drag region by blocking
    /// the mouse entirely (`.occlude()`), which also swallows every event
    /// meant for content painted behind it.
    NoDrag,
}

/// An identifier for a [Hitbox] which also includes [HitboxBehavior].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct HitboxId(u64);

#[cfg(any(test, feature = "test-support"))]
impl HitboxId {
    /// A placeholder HitboxId exclusively for integration testing API's that
    /// need a hitbox but where the value of the hitbox does not matter. The
    /// alternative is to make the Hitbox optional but that complicates the
    /// implementation.
    pub const fn placeholder() -> Self {
        Self(0)
    }
}

impl HitboxId {
    /// vue-native fork: the id of a PICK record ([`Window::vn_insert_pick`]),
    /// which is in [`Frame::vn_tagged_hitboxes`] but never in
    /// [`Frame::hitboxes`], so no hit test of gpui's own ever hovers it.
    pub const VN_PICK: HitboxId = HitboxId(u64::MAX);

    /// Checks if the hitbox with this ID is currently hovered. Returns `false` during keyboard
    /// input modality so that keyboard navigation suppresses hover highlights. Except when handling
    /// `ScrollEvent`, this is typically what you want when determining whether to handle mouse
    /// events or paint hover styles.
    ///
    /// See [`Hitbox::is_hovered`] for details.
    pub fn is_hovered(self, window: &Window) -> bool {
        // If this hitbox has captured the pointer, it's always considered hovered
        if window.captured_hitbox == Some(self) && !window.vn_cancelling_press {
            return true;
        }
        if window.last_input_was_keyboard() {
            return false;
        }
        self.hit_test(window)
    }

    /// Checks if the hitbox with this ID is currently hovered, regardless of the last
    /// input modality used.
    ///
    /// See [`HitboxId::is_hovered`] for more details.
    pub(crate) fn is_hovered_ignoring_last_input(self, window: &Window) -> bool {
        // If this hitbox has captured the pointer, it's always considered hovered
        if window.captured_hitbox == Some(self) && !window.vn_cancelling_press {
            return true;
        }
        self.hit_test(window)
    }

    fn hit_test(self, window: &Window) -> bool {
        // vue-native fork: a pointer that is not in the window hovers nothing,
        // wherever `mouse_position` says it is (`Window::pointer_inside`). A
        // browser shows no `:hover` under a cursor that is over another
        // window, or that has left this one.
        if !window.pointer_inside {
            return false;
        }
        let hit_test = &window.mouse_hit_test;
        for id in hit_test.ids.iter().take(hit_test.hover_hitbox_count) {
            if self == *id {
                return true;
            }
        }
        false
    }

    /// Checks if the hitbox with this ID contains the mouse and should handle scroll events.
    /// Typically this should only be used when handling `ScrollEvent`, and otherwise
    /// `is_hovered` should be used. See the documentation of `Hitbox::is_hovered` for details about
    /// this distinction.
    pub fn should_handle_scroll(self, window: &Window) -> bool {
        window.mouse_hit_test.ids.contains(&self)
    }

    pub(crate) fn next(self) -> HitboxId {
        HitboxId(self.0.wrapping_add(1))
    }
}

/// The axis-aligned bounding box of `bounds` after `matrix`.
///
/// `matrix` is a DEVICE-space transform (that is what the primitives carry)
/// and `bounds` are logical pixels, so the corners are scaled in and back
/// out again; at scale 1 the two cancel. Exact for a translation, a
/// superset for a rotation — see the caller in
/// [`Window::with_content_mask`].
#[inline]
fn transform_bounds(
    matrix: TransformationMatrix,
    bounds: Bounds<Pixels>,
    scale_factor: f32,
) -> Bounds<Pixels> {
    if matrix.is_unit() {
        return bounds;
    }
    // `TransformationMatrix::apply` is unit-agnostic (it multiplies the raw
    // floats), so the conversion is explicit: logical in, device through the
    // matrix, logical out.
    let map = |p: Point<Pixels>| {
        let d = matrix.apply(Point::new(
            px(p.x.0 * scale_factor),
            px(p.y.0 * scale_factor),
        ));
        Point::new(px(d.x.0 / scale_factor), px(d.y.0 / scale_factor))
    };
    let corners = [
        map(bounds.origin),
        map(bounds.top_right()),
        map(bounds.bottom_left()),
        map(bounds.bottom_right()),
    ];
    let min_x = corners.iter().map(|p| p.x).fold(Pixels::MAX, Pixels::min);
    let max_x = corners.iter().map(|p| p.x).fold(Pixels::MIN, Pixels::max);
    let min_y = corners.iter().map(|p| p.y).fold(Pixels::MAX, Pixels::min);
    let max_y = corners.iter().map(|p| p.y).fold(Pixels::MIN, Pixels::max);
    Bounds::from_corners(Point::new(min_x, min_y), Point::new(max_x, max_y))
}

/// vue-native fork: a content mask mapped like [`transform_bounds`]. Its radii
/// survive a translation and a positive scale. A non-uniform scale takes the
/// smaller factor, a circular corner inside the elliptical one, so the clip
/// shows a little more rather than less. A rotation, skew or flip drops the
/// radii, leaving the square bounding box that `transform_bounds` gives.
/// The key of `spec`'s history on `element`, 0 for none.
fn vn_history_key(element: u64, spec: &EffectSpec) -> u64 {
    use std::hash::{Hash, Hasher};
    if element == 0 || spec.flags & crate::EFFECT_FLAG_HISTORY == 0 {
        return 0;
    }
    let mut hasher = collections::FxHasher::default();
    (element, spec.id).hash(&mut hasher);
    hasher.finish().max(1)
}

/// The phase an effect's `[SkAnimated]` speed has accumulated: its integral
/// over the effect clock, so a change of speed bends the motion instead of
/// rescaling all the time elapsed since the clock's zero. It starts at
/// `speed * time`, which is what an unchanged speed gives anyway.
#[derive(Clone, Copy, Debug, PartialEq)]
struct VnEffectPhase {
    at: f32,
    phase: f64,
}

impl VnEffectPhase {
    /// Seconds an element may go unpainted before its phase is forgotten.
    const KEEP: f32 = 10.;

    fn advance(previous: Option<Self>, speed: f32, now: f32) -> Self {
        match previous {
            None => Self {
                at: now,
                phase: f64::from(speed) * f64::from(now),
            },
            Some(previous) if now > previous.at => Self {
                at: now,
                phase: previous.phase + f64::from(speed) * f64::from(now - previous.at),
            },
            Some(previous) => previous,
        }
    }

    /// The speed the shader reads in place of the authored one: `time` times
    /// it is the phase.
    fn speed(&self, now: f32) -> Option<f32> {
        (now > 1e-3).then(|| (self.phase / f64::from(now)) as f32)
    }
}

fn vn_phase_key(element: u64, spec: &EffectSpec) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = collections::FxHasher::default();
    (element, spec.id, "phase").hash(&mut hasher);
    hasher.finish()
}

fn transform_mask(
    matrix: TransformationMatrix,
    mask: ContentMask<Pixels>,
    scale_factor: f32,
) -> ContentMask<Pixels> {
    let bounds = transform_bounds(matrix, mask.bounds, scale_factor);
    if !mask.is_rounded() || matrix.is_unit() {
        return ContentMask {
            bounds,
            corner_radii: mask.corner_radii,
            corner_shapes: mask.corner_shapes,
        };
    }
    let [[a, b], [c, d]] = matrix.rotation_scale;
    let (corner_radii, corner_shapes) = if b == 0. && c == 0. && a > 0. && d > 0. {
        let factor = a.min(d);
        let radii = mask
            .corner_radii
            .map(|radius| *radius * factor)
            .clamp_radii_for_quad_size(bounds.size);
        (radii, mask.corner_shapes.scale(factor))
    } else {
        (Corners::default(), CornerShapes::default())
    };
    ContentMask {
        bounds,
        corner_radii,
        corner_shapes,
    }
}

/// A rectangular region that potentially blocks hitboxes inserted prior.
/// See [Window::insert_hitbox] for more details.
#[derive(Clone, Debug)]
pub struct Hitbox {
    /// A unique identifier for the hitbox.
    pub id: HitboxId,
    /// The bounds of the hitbox.
    pub bounds: Bounds<Pixels>,
    /// The content mask when the hitbox was inserted.
    pub content_mask: ContentMask<Pixels>,
    /// Flags that specify hitbox behavior.
    pub behavior: HitboxBehavior,
    /// The composed CSS `transform` in force when the hitbox was inserted, in
    /// DEVICE space (the same matrix the primitives carry).
    ///
    /// `bounds` stays the UNTRANSFORMED rect, because that is the frame the
    /// element and everything that reads a hitbox (autoscroll, tooltip
    /// placement, `Hitbox::bounds`) thinks in. Hit-testing therefore maps the
    /// pointer BACKWARDS through this rather than mapping the rect forwards —
    /// see [`Frame::hit_test`].
    pub transformation: TransformationMatrix,
    /// vue-native fork: the `clip-path` shapes that are no rounded rectangle
    /// around the hitbox when it was inserted, in window device pixels. A
    /// point outside any of them does not hit it (CSS Masking 1 §5).
    pub vn_clip: Option<Arc<crate::VnClipNode>>,
}

impl_deref!([] Hitbox => bounds: Bounds<Pixels>);

impl Hitbox {
    /// Checks if the hitbox is currently hovered. Returns `false` during keyboard input modality
    /// so that keyboard navigation suppresses hover highlights. Except when handling
    /// `ScrollEvent`, this is typically what you want when determining whether to handle mouse
    /// events or paint hover styles.
    ///
    /// This can return `false` even when the hitbox contains the mouse, if a hitbox in front of
    /// this sets `HitboxBehavior::BlockMouse` (`InteractiveElement::occlude`) or
    /// `HitboxBehavior::BlockMouseExceptScroll` (`InteractiveElement::block_mouse_except_scroll`),
    /// or if the current input modality is keyboard (see [`Window::last_input_was_keyboard`]).
    ///
    /// Handling of `ScrollEvent` should typically use `should_handle_scroll` instead.
    /// Concretely, this is due to use-cases like overlays that cause the elements under to be
    /// non-interactive while still allowing scrolling. More abstractly, this is because
    /// `is_hovered` is about element interactions directly under the mouse - mouse moves, clicks,
    /// hover styling, etc. In contrast, scrolling is about finding the current outer scrollable
    /// container.
    pub fn is_hovered(&self, window: &Window) -> bool {
        self.id.is_hovered(window)
    }

    /// Checks whether this hitbox would be hovered at `position`, regardless of the current input
    /// modality or mouse position.
    pub fn is_hovered_at(&self, position: Point<Pixels>, window: &Window) -> bool {
        // Our hit test maps the pointer back through each hitbox's transform, so
        // it needs the window's scale factor (see `Frame::hit_test`).
        let hit_test = window
            .rendered_frame
            .hit_test(position, window.scale_factor);
        hit_test
            .ids
            .iter()
            .take(hit_test.hover_hitbox_count)
            .any(|id| self.id == *id)
    }

    /// Checks if the hitbox contains the mouse and should handle scroll events. Typically this
    /// should only be used when handling `ScrollEvent`, and otherwise `is_hovered` should be
    /// used. See the documentation of `Hitbox::is_hovered` for details about this distinction.
    ///
    /// This can return `false` even when the hitbox contains the mouse, if a hitbox in front of
    /// this sets `HitboxBehavior::BlockMouse` (`InteractiveElement::occlude`).
    pub fn should_handle_scroll(&self, window: &Window) -> bool {
        self.id.should_handle_scroll(window)
    }
}

/// vue-native fork: the bit an embedder ORs into a hitbox tag
/// ([`Window::set_hitbox_tag`]) for a box that belongs to the node but is not
/// where the node is — a scroll container's wheel viewport, inserted after
/// the content it covers. [`Window::vn_tags_at`] leaves such boxes out;
/// [`Window::vn_restrict_mouse_hit`] judges them by the node.
pub const VN_TAG_PASSIVE: u32 = 1 << 31;

/// vue-native fork: which mouse event a [`VnHitRefiner`] is refining.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum VnHitKind {
    /// A [`MouseDownEvent`](crate::MouseDownEvent).
    Down,
    /// A [`MouseUpEvent`].
    Up,
    /// A [`ScrollEvent`](crate::ScrollEvent).
    Scroll,
}

/// vue-native fork: the embedder's say over which hitboxes a mouse event is
/// for, run once per press, release and wheel before any listener sees it.
/// See [`Window::set_vn_hit_refiner`].
pub type VnHitRefiner = Rc<dyn Fn(VnHitKind, Point<Pixels>, &mut Window, &mut App)>;

/// vue-native fork: see [`Window::set_vn_touch_handler`].
pub type VnTouchHandler = Rc<dyn Fn(&TouchEvent, &mut Window, &mut App) -> bool>;

/// vue-native fork: how [`Window::vn_lock_pointer`] holds the pointer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum VnPointerLock {
    /// The platform hides and holds the cursor ([`PlatformWindow::lock_pointer`]).
    System {
        /// The device's own counts, without pointer acceleration.
        unadjusted: bool,
    },
    /// gpui's half alone, for tests: mouse events hold still at the lock position and moves
    /// report how far their own position moved. The cursor is left alone.
    Simulated,
}

/// How the hitbox affects mouse behavior.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum HitboxBehavior {
    /// Normal hitbox mouse behavior, doesn't affect mouse handling for other hitboxes.
    #[default]
    Normal,

    /// All hitboxes behind this hitbox will be ignored and so will have `hitbox.is_hovered() ==
    /// false` and `hitbox.should_handle_scroll() == false`. Typically for elements this causes
    /// skipping of all mouse events, hover styles, and tooltips. This flag is set by
    /// [`InteractiveElement::occlude`].
    ///
    /// For mouse handlers that check those hitboxes, this behaves the same as registering a
    /// bubble-phase handler for every mouse event type:
    ///
    /// ```ignore
    /// window.on_mouse_event(move |_: &EveryMouseEventTypeHere, phase, window, cx| {
    ///     if phase == DispatchPhase::Capture && hitbox.is_hovered(window) {
    ///         cx.stop_propagation();
    ///     }
    /// })
    /// ```
    ///
    /// This has effects beyond event handling - any use of hitbox checking, such as hover
    /// styles and tooltips. These other behaviors are the main point of this mechanism. An
    /// alternative might be to not affect mouse event handling - but this would allow
    /// inconsistent UI where clicks and moves interact with elements that are not considered to
    /// be hovered.
    BlockMouse,

    /// All hitboxes behind this hitbox will have `hitbox.is_hovered() == false`, even when
    /// `hitbox.should_handle_scroll() == true`. Typically for elements this causes all mouse
    /// interaction except scroll events to be ignored - see the documentation of
    /// [`Hitbox::is_hovered`] for details. This flag is set by
    /// [`InteractiveElement::block_mouse_except_scroll`].
    ///
    /// For mouse handlers that check those hitboxes, this behaves the same as registering a
    /// bubble-phase handler for every mouse event type **except** `ScrollEvent`:
    ///
    /// ```ignore
    /// window.on_mouse_event(move |_: &EveryMouseEventTypeExceptScroll, phase, window, cx| {
    ///     if phase == DispatchPhase::Bubble && hitbox.should_handle_scroll(window) {
    ///         cx.stop_propagation();
    ///     }
    /// })
    /// ```
    ///
    /// See the documentation of [`Hitbox::is_hovered`] for details of why `ScrollEvent` is
    /// handled differently than other mouse events. If also blocking these scroll events is
    /// desired, then a `cx.stop_propagation()` handler like the one above can be used.
    ///
    /// This has effects beyond event handling - this affects any use of `is_hovered`, such as
    /// hover styles and tooltips. These other behaviors are the main point of this mechanism.
    /// An alternative might be to not affect mouse event handling - but this would allow
    /// inconsistent UI where clicks and moves interact with elements that are not considered to
    /// be hovered.
    BlockMouseExceptScroll,
}

/// An identifier for a tooltip.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct TooltipId(usize);

impl TooltipId {
    /// Checks if the tooltip is currently hovered.
    pub fn is_hovered(&self, window: &Window) -> bool {
        window
            .tooltip_bounds
            .as_ref()
            .is_some_and(|tooltip_bounds| {
                tooltip_bounds.id == *self
                    && tooltip_bounds.bounds.contains(&window.mouse_position())
            })
    }
}

pub(crate) struct TooltipBounds {
    id: TooltipId,
    bounds: Bounds<Pixels>,
}

#[derive(Clone)]
pub(crate) struct TooltipRequest {
    id: TooltipId,
    tooltip: AnyTooltip,
}

/// The ids of the elements being drawn, root first, with the hash of every
/// prefix alongside: a [`GlobalElementId`] for the current element is then
/// the ids cloned out and the hash on top of the stack, without walking the
/// path — the ids of every ancestor, string names byte by byte — for each
/// element on every frame.
#[derive(Clone, Default)]
pub(crate) struct ElementIdStack {
    ids: SmallVec<[ElementId; 32]>,
    hashes: SmallVec<[PathHash; 32]>,
}

impl ElementIdStack {
    pub(crate) fn push(&mut self, id: ElementId) {
        self.hashes.push(self.hash().extend(&id));
        self.ids.push(id);
    }

    pub(crate) fn pop(&mut self) -> Option<ElementId> {
        self.hashes.pop();
        self.ids.pop()
    }

    pub(crate) fn clear(&mut self) {
        self.ids.clear();
        self.hashes.clear();
    }

    /// The hash of the whole path on the stack.
    fn hash(&self) -> PathHash {
        self.hashes.last().copied().unwrap_or(PathHash::EMPTY)
    }

    pub(crate) fn global_id(&self) -> GlobalElementId {
        GlobalElementId::with_hash(&self.ids, self.hash())
    }
}

impl std::ops::Deref for ElementIdStack {
    type Target = [ElementId];

    fn deref(&self) -> &Self::Target {
        &self.ids
    }
}

pub(crate) struct DeferredDraw {
    current_view: EntityId,
    priority: usize,
    parent_node: DispatchNodeId,
    element_id_stack: ElementIdStack,
    text_style_stack: Vec<TextStyleRefinement>,
    content_mask: Option<ContentMask<Pixels>>,
    rem_size: Pixels,
    element: Option<AnyElement>,
    absolute_offset: Point<Pixels>,
    /// The CSS `transform` in force where the element was deferred FROM.
    ///
    /// A deferred draw is replayed at the top of the frame, where the transform
    /// stack is empty — so without this, an element that escapes its siblings'
    /// paint order (`position: fixed`, `z-index`) also escapes its ancestors'
    /// transforms and paints somewhere nobody asked for. A `z-10` sticky header
    /// inside a `translate(-50%, -50%)` dialog landed half the window away from
    /// the dialog it belongs to.
    element_transform: TransformationMatrix,
    /// vue-native fork: the accessibility node on top of the stack where the
    /// element was deferred FROM, which its nodes belong under
    /// (`A11yNodeBuilder::begin_adopted`). `None` when accessibility was off.
    a11y_parent: Option<accesskit::NodeId>,
    /// vue-native fork: where the draw sorts among draws of equal `priority`,
    /// compared lexicographically — see [`crate::Deferred::with_stack_key`].
    /// `None` sorts first.
    vn_stack: Option<Rc<[u128]>>,
    /// vue-native fork: the opacity in force where the element was deferred
    /// FROM. Like the transform, it would otherwise be lost at the top of the
    /// frame: CSS applies an ancestor's `opacity` to everything inside it,
    /// out-of-flow descendants included.
    element_opacity: f32,
    /// vue-native fork: the light limit in force where the element was
    /// deferred FROM ([`Window::vn_with_light_limit`]).
    vn_light_limit: Option<f32>,
    /// vue-native fork: the `clip-path` shapes in force where the element
    /// was deferred FROM, taken with the content mask (none when the draw
    /// escapes its ancestors' clips). Its prepaint re-enters them, and its
    /// paint re-opens an isolated layer for each ([`Window::vn_with_clip_shape`]).
    vn_clip: Option<Arc<crate::VnClipNode>>,
    /// vue-native fork: the `[SkContent]` effect the draw was deferred from
    /// inside, which paints it into its content ([`VnDeferScope`]).
    vn_scope: Option<VnDeferScope>,
    prepaint_range: Range<PrepaintStateIndex>,
    paint_range: Range<PaintIndex>,
    /// The entities the deferred element accessed while it was last drawn, in
    /// any phase, restored when its prepaint is reused.
    accessed_entities: FxHashSet<EntityId>,
}

/// vue-native fork: an element whose effect reads its own content. A draw
/// deferred from inside it (a positioned descendant) paints into that
/// content, after the element's in-flow subtree, rather than after the whole
/// tree where the effect never sees it. `id` is the element's
/// [`vn_element_key`]; `clip` the clip stack its subtree prepainted in, which
/// the content group is already inside of.
#[derive(Clone, Debug)]
pub(crate) struct VnDeferScope {
    id: u64,
    clip: Option<Arc<crate::VnClipNode>>,
}

/// vue-native fork: an element's identity for per-element paint state, 0
/// for none. Views are left out: a cached subtree is painted inside its view
/// on one frame and replayed without it on the next.
pub(crate) fn vn_element_key(id: Option<&GlobalElementId>) -> u64 {
    use std::hash::{Hash, Hasher};
    id.map_or(0, |id| {
        let mut hasher = collections::FxHasher::default();
        for id in id.iter() {
            if !matches!(id, ElementId::View(_)) {
                id.hash(&mut hasher);
            }
        }
        hasher.finish().max(1)
    })
}

impl DeferredDraw {
    /// The paint order: `priority`, then the embedder's stack key.
    fn order(&self) -> (usize, Option<&[u128]>) {
        (self.priority, self.vn_stack.as_deref())
    }
}

pub(crate) struct Frame {
    pub(crate) focus: Option<FocusId>,
    pub(crate) window_active: bool,
    pub(crate) element_states: FxHashMap<(GlobalElementId, TypeId), ElementStateBox>,
    accessed_element_states: Vec<(GlobalElementId, TypeId)>,
    pub(crate) mouse_listeners: Vec<Option<AnyMouseListener>>,
    pub(crate) dispatch_tree: DispatchTree,
    pub(crate) scene: Scene,
    pub(crate) hitboxes: Vec<Hitbox>,
    /// vue-native fork: the hitboxes inserted while [`Window::hitbox_tag`] was
    /// non-zero, paired with the tag in force.
    ///
    /// An embedder that mirrors its own retained tree into gpui elements has no
    /// other way to get from one of ITS node ids to the hitbox gpui made for it
    /// — and without that, `Hitbox::is_hovered_at` (the only public door onto
    /// gpui's hit test) cannot be asked about a node. Insertion order is
    /// preserved, and an element's own hitbox is inserted before any of its
    /// descendants', so the FIRST entry for a tag is that node's own box.
    pub(crate) vn_tagged_hitboxes: Vec<(u32, Hitbox)>,
    /// vue-native fork: [`Frame::hitboxes`]' indices in PAINT order, which
    /// [`Frame::hit_test`] walks topmost-first. Empty means insertion order.
    ///
    /// Hitboxes are inserted in prepaint order, and deferred draws prepaint in
    /// nesting rounds: a draw nested one round deeper is inserted after every
    /// draw of the round before, wherever it paints. Hit-testing by insertion
    /// let a box that paints UNDER a later overlay take its clicks. The vector
    /// itself is not reordered, because cached views replay ranges of it.
    pub(crate) vn_hit_order: Vec<u32>,
    /// vue-native fork: the slice of [`Frame::vn_tagged_hitboxes`] the
    /// deferred draws' prepaint inserted — what
    /// [`Frame::vn_tagged_paint_order`] reorders, as `vn_hit_order` does the
    /// hitboxes.
    pub(crate) vn_deferred_tagged: Range<usize>,
    /// vue-native fork: [`Frame::vn_tagged_paint_order`], worked out on the
    /// first question about this frame and kept until it is cleared.
    vn_tagged_order: std::cell::OnceCell<Option<Vec<u32>>>,
    pub(crate) window_control_hitboxes: Vec<(WindowControlArea, Hitbox)>,
    pub(crate) deferred_draws: Vec<DeferredDraw>,
    pub(crate) input_handlers: Vec<Option<PlatformInputHandler>>,
    pub(crate) tooltip_requests: Vec<Option<TooltipRequest>>,
    pub(crate) cursor_styles: Vec<CursorStyleRequest>,
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) debug_bounds: FxHashMap<String, Bounds<Pixels>>,
    #[cfg(any(test, feature = "test-support"))]
    debug_bounds_records: Vec<(String, Bounds<Pixels>)>,
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub(crate) next_inspector_instance_ids: FxHashMap<Rc<crate::InspectorElementPath>, usize>,
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub(crate) inspector_hitboxes: FxHashMap<HitboxId, crate::InspectorElementId>,
    pub(crate) tab_stops: TabStopMap,
}

#[derive(Clone, Default)]
pub(crate) struct PrepaintStateIndex {
    hitboxes_index: usize,
    /// vue-native fork: the embedder's tagged-hitbox list is a frame structure
    /// like `hitboxes` beside it, so a reused prepaint span has to carry its
    /// slice forward too — see [`Window::reuse_prepaint`].
    vn_tagged_hitboxes_index: usize,
    tooltips_index: usize,
    deferred_draws_index: usize,
    dispatch_tree_index: usize,
    accessed_element_states_index: usize,
    line_layout_index: LineLayoutIndex,
}

#[derive(Clone, Default)]
pub(crate) struct PaintIndex {
    scene_index: usize,
    #[cfg(any(test, feature = "test-support"))]
    debug_bounds_index: usize,
    mouse_listeners_index: usize,
    input_handlers_index: usize,
    cursor_styles_index: usize,
    window_control_hitboxes_index: usize,
    accessed_element_states_index: usize,
    tab_handle_index: usize,
    line_layout_index: LineLayoutIndex,
}

impl Frame {
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn record_debug_bounds(&mut self, selector: String, bounds: Bounds<Pixels>) {
        self.debug_bounds.insert(selector.clone(), bounds);
        self.debug_bounds_records.push((selector, bounds));
    }

    pub(crate) fn new(dispatch_tree: DispatchTree) -> Self {
        Frame {
            focus: None,
            window_active: false,
            element_states: FxHashMap::default(),
            accessed_element_states: Vec::new(),
            mouse_listeners: Vec::new(),
            dispatch_tree,
            scene: Scene::default(),
            hitboxes: Vec::new(),
            vn_tagged_hitboxes: Vec::new(),
            vn_hit_order: Vec::new(),
            vn_deferred_tagged: 0..0,
            vn_tagged_order: std::cell::OnceCell::new(),
            window_control_hitboxes: Vec::new(),
            deferred_draws: Vec::new(),
            input_handlers: Vec::new(),
            tooltip_requests: Vec::new(),
            cursor_styles: Vec::new(),

            #[cfg(any(test, feature = "test-support"))]
            debug_bounds: FxHashMap::default(),
            #[cfg(any(test, feature = "test-support"))]
            debug_bounds_records: Vec::new(),

            #[cfg(any(feature = "inspector", debug_assertions))]
            next_inspector_instance_ids: FxHashMap::default(),

            #[cfg(any(feature = "inspector", debug_assertions))]
            inspector_hitboxes: FxHashMap::default(),
            tab_stops: TabStopMap::default(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.element_states.clear();
        self.accessed_element_states.clear();
        self.mouse_listeners.clear();
        self.dispatch_tree.clear();
        self.scene.clear();
        self.input_handlers.clear();
        self.tooltip_requests.clear();
        self.cursor_styles.clear();
        self.hitboxes.clear();
        self.vn_tagged_hitboxes.clear();
        self.vn_hit_order.clear();
        self.vn_deferred_tagged = 0..0;
        self.vn_tagged_order = std::cell::OnceCell::new();
        self.window_control_hitboxes.clear();
        self.deferred_draws.clear();
        self.tab_stops.clear();
        self.focus = None;

        #[cfg(any(test, feature = "test-support"))]
        {
            self.debug_bounds.clear();
            self.debug_bounds_records.clear();
        }

        #[cfg(any(feature = "inspector", debug_assertions))]
        {
            self.next_inspector_instance_ids.clear();
            self.inspector_hitboxes.clear();
        }
    }

    pub(crate) fn cursor_style(&self, window: &Window) -> Option<CursorStyle> {
        self.cursor_styles
            .iter()
            .rev()
            .fold_while(None, |style, request| match request.hitbox_id {
                None => Done(Some(request.style)),
                Some(hitbox_id) => Continue(style.or_else(|| {
                    hitbox_id
                        .is_hovered_ignoring_last_input(window)
                        .then_some(request.style)
                })),
            })
            .into_inner()
    }

    /// Is `position` (window space) inside `hitbox`, as the hit test sees it?
    fn box_contains(hitbox: &Hitbox, position: Point<Pixels>, scale_factor: f32) -> bool {
        // A transformed element keeps its untransformed `bounds`, so the
        // POINTER is mapped back into the element's own frame rather than
        // the rect being mapped forward into a polygon. That keeps the test
        // a rectangle containment (exact for rotation and scale alike) and
        // costs nothing at all when there is no transform.
        //
        // The matrix is in DEVICE space (it is the same one the primitives
        // carry), so the pointer goes there and back; at scale 1 the two
        // conversions cancel and this is what it always was.
        //
        // A singular matrix (`scale(0)`) has no inverse, which is the right
        // answer: an element scaled to nothing is not hittable, exactly as
        // in a browser.
        let local = if hitbox.transformation.is_unit() {
            position
        } else {
            match hitbox.transformation.inverse() {
                Some(inverse) => {
                    let d = inverse.apply(Point::new(
                        px(position.x.0 * scale_factor),
                        px(position.y.0 * scale_factor),
                    ));
                    Point::new(px(d.x.0 / scale_factor), px(d.y.0 / scale_factor))
                }
                None => return false,
            }
        };
        // The CONTENT MASK is a window-space rect (see
        // `Window::with_content_mask`, which maps it through the transform
        // in force when it was pushed), so it is tested against the pointer
        // as it came in — not against the element-local one. Testing both in
        // one intersected rect was only right while transforms did not
        // exist: a `translate(-50%, -50%)` dialog painted 500px to the left
        // of a clip rect that had not moved, and every clipping element
        // inside it hit-tested against a region it no longer covered.
        hitbox.content_mask.contains(&position)
            && hitbox.bounds.contains(&local)
            // vue-native fork: and inside every `clip-path` shape around it,
            // which is in window device pixels.
            && hitbox.vn_clip.as_ref().is_none_or(|clip| {
                clip.contains([position.x.0 * scale_factor, position.y.0 * scale_factor])
            })
    }

    /// vue-native fork: [`Frame::vn_tagged_hitboxes`]' indices in PAINT
    /// order — what [`Frame::compute_hit_order`]-style reordering does for
    /// the hitboxes, done for the tagged list, which also holds the pick
    /// records no hitbox list has. `None` means insertion order is paint
    /// order (no deferred draw inserted anything). Worked out once per frame,
    /// on the first question.
    fn vn_tagged_paint_order(&self) -> Option<&[u32]> {
        self.vn_tagged_order
            .get_or_init(|| {
                let deferred = self.vn_deferred_tagged.clone();
                if deferred.is_empty() {
                    return None;
                }
                let len = self.vn_tagged_hitboxes.len();
                let mut order: Vec<u32> = Vec::with_capacity(len);
                order.extend(0..deferred.start as u32);
                let draws = &self.deferred_draws;
                let mut traversal = (0..draws.len()).collect::<Vec<_>>();
                traversal.sort_by(|a, b| draws[*a].order().cmp(&draws[*b].order()));
                for ix in traversal {
                    let range = &draws[ix].prepaint_range;
                    let (start, end) = (
                        range.start.vn_tagged_hitboxes_index,
                        range.end.vn_tagged_hitboxes_index,
                    );
                    if start >= deferred.start && end <= deferred.end && start < end {
                        order.extend(start as u32..end as u32);
                    }
                }
                order.extend(deferred.end as u32..len as u32);
                // Anything a draw's range did not account for keeps insertion
                // order rather than vanishing (as `compute_hit_order`).
                (order.len() == len).then_some(order)
            })
            .as_deref()
    }

    // The iterator is stack-only: native WM_NCHITTEST can precede every mouse
    // move, so constructing its paint-order traversal must not allocate.
    fn topmost_hitboxes(&self) -> impl Iterator<Item = &Hitbox> {
        let in_paint_order = self.vn_hit_order.len() == self.hitboxes.len();
        (0..self.hitboxes.len()).rev().map(move |index| {
            let index = if in_paint_order {
                self.vn_hit_order[index] as usize
            } else {
                index
            };
            &self.hitboxes[index]
        })
    }

    pub(crate) fn hit_test(&self, position: Point<Pixels>, scale_factor: f32) -> HitTest {
        let mut set_hover_hitbox_count = false;
        let mut hit_test = HitTest::default();
        for hitbox in self.topmost_hitboxes() {
            if Self::box_contains(hitbox, position, scale_factor) {
                hit_test.ids.push(hitbox.id);
                if !set_hover_hitbox_count
                    && hitbox.behavior == HitboxBehavior::BlockMouseExceptScroll
                {
                    hit_test.hover_hitbox_count = hit_test.ids.len();
                    set_hover_hitbox_count = true;
                }
                if hitbox.behavior == HitboxBehavior::BlockMouse {
                    break;
                }
            }
        }
        if !set_hover_hitbox_count {
            hit_test.hover_hitbox_count = hit_test.ids.len();
        }
        hit_test
    }

    pub(crate) fn focus_path(&self) -> SmallVec<[FocusId; 8]> {
        self.focus
            .map(|focus_id| self.dispatch_tree.focus_path(focus_id))
            .unwrap_or_default()
    }

    pub(crate) fn finish(&mut self, prev_frame: &mut Self) {
        for element_state_key in &self.accessed_element_states {
            if let Some((element_state_key, element_state)) =
                prev_frame.element_states.remove_entry(element_state_key)
            {
                self.element_states.insert(element_state_key, element_state);
            }
        }

        self.scene.finish();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd)]
enum InputModality {
    Mouse,
    Keyboard,
    Touch,
}

/// vue-native fork: what an effect's host-filled pointer parameters read, and
/// the views whose effects read them.
struct VnEffectPointer {
    /// Effect-clock seconds of the last move, entry and exit; the pointer is
    /// inside while `entered > left`.
    moved: f32,
    entered: f32,
    left: f32,
    /// Notified on the next pointer change, and re-registered when they paint.
    views: FxHashSet<EntityId>,
}

impl VnEffectPointer {
    /// Long enough ago for any fade an effect keys off these times to be over.
    const NEVER: f32 = -1.0e4;

    fn new(inside: bool) -> Self {
        let (entered, left) = if inside {
            (Self::NEVER, Self::NEVER - 1.)
        } else {
            (Self::NEVER - 1., Self::NEVER)
        };
        Self {
            moved: Self::NEVER,
            entered,
            left,
            views: FxHashSet::default(),
        }
    }

    fn update(&mut self, was_inside: bool, inside: bool, moved: bool, cx: &mut App) {
        if was_inside == inside && !moved {
            return;
        }
        let now = crate::effect_clock_seconds();
        if moved {
            self.moved = now;
        }
        if inside && !was_inside {
            self.entered = now;
        } else if was_inside && !inside {
            self.left = now;
        }
        for view in self.views.drain() {
            cx.notify(view);
        }
    }

    fn times(&self) -> (f32, f32, f32) {
        (self.moved, self.entered, self.left)
    }

    fn restore(&mut self, times: (f32, f32, f32), cx: &mut App) {
        if times == self.times() {
            return;
        }
        (self.moved, self.entered, self.left) = times;
        for view in self.views.drain() {
            cx.notify(view);
        }
    }
}

/// Holds the state for a specific window.
pub struct Window {
    pub(crate) handle: AnyWindowHandle,
    pub(crate) invalidator: WindowInvalidator,
    surface_frame_waker: Option<crate::SurfaceFrameWaker>,
    pub(crate) removed: bool,
    pub(crate) platform_window: Box<dyn PlatformWindow>,
    pub(crate) display_id: Option<DisplayId>,
    pub(crate) display_observers: SingleSubscriberSet<AnyObserver>,
    is_resizable: bool,
    is_minimizable: bool,
    last_window_bounds: WindowBounds,
    sprite_atlas: Arc<dyn PlatformAtlas>,
    text_system: Rc<WindowTextSystem>,
    text_rendering_mode: Rc<Cell<TextRenderingMode>>,
    rem_size: Pixels,
    /// The stack of override values for the window's rem size.
    ///
    /// This is used by `with_rem_size` to allow rendering an element tree with
    /// a given rem size.
    rem_size_override_stack: SmallVec<[Pixels; 8]>,
    pub(crate) viewport_size: Size<Pixels>,
    layout_engine: Option<TaffyLayoutEngine>,
    pub(crate) root: Option<AnyView>,
    pub(crate) element_id_stack: ElementIdStack,
    pub(crate) text_style_stack: Vec<TextStyleRefinement>,
    pub(crate) rendered_entity_stack: Vec<EntityId>,
    pub(crate) element_offset_stack: Vec<Point<Pixels>>,
    pub(crate) element_opacity: f32,
    /// vue-native fork: the brightest a colour painted now may be, in units of SDR white
    /// ([`Window::vn_with_light_limit`]); `None` for no bound.
    vn_light_limit: Option<f32>,
    /// vue-native fork: [`Window::vn_light_limit`] outside every element's
    /// ([`Window::vn_set_light_base`]).
    vn_light_base: Option<f32>,
    /// vue-native fork: whether an element's own limit is in force, which a new base must not
    /// replace even when the two are the same number.
    vn_light_scoped: bool,
    /// vue-native fork: the opacity the enclosing content-effect groups take
    /// off their content ([`Window::vn_with_effect_content`] paints it at 1 and
    /// composites the group at that opacity), multiplied. 1 outside any.
    vn_group_opacity: f32,
    /// vue-native fork: the colour [`Window::paint_image`] tints with
    /// ([`Window::with_image_tint`]); transparent outside a tint scope.
    element_image_tint: Hsla,
    /// The HDR tile's headroom and whether to preserve signed RGB.
    element_image_headroom: (f32, bool),
    /// vue-native fork: page frames handed to the platform so far.
    vn_frames_submitted: u64,
    vn_on_frame_submitted: Option<Box<dyn FnMut(VnSubmittedFrame<'_>)>>,
    /// The composed CSS `transform` of every ancestor currently being painted,
    /// in DEVICE space. Identity outside a `Style::vn_transform`.
    ///
    /// A field rather than a stack, for the same reason `element_opacity` is:
    /// every push already has to compose with what is above it, so the "stack"
    /// is one saved value per frame of the paint recursion and lives on the
    /// Rust stack instead.
    pub(crate) element_transform: TransformationMatrix,
    /// vue-native fork: the embedder node id every hitbox inserted from here
    /// down is recorded under (0 = record nothing). See
    /// [`Frame::vn_tagged_hitboxes`].
    vn_hitbox_tag: u32,
    /// vue-native fork: no element has prepainted yet under the tag that
    /// [`Window::with_hitbox_tag`] set, so the next one is the tagged node's
    /// own. See [`Window::note_tagged_transform`].
    vn_tag_fresh: bool,
    /// vue-native fork: the tagged node's whole `transform` (ancestors' and
    /// its own), when it has one of its own.
    vn_tag_transform: Option<TransformationMatrix>,
    /// vue-native fork: while set, EVERY element gets a hitbox, not only an
    /// interactive one — the same thing gpui's own inspector does while it is
    /// picking, and for the same reason: a hit test can only answer for a node
    /// that has a hitbox.
    vn_tag_every_hitbox: bool,
    /// vue-native fork: while set, an element that gets no hitbox records a
    /// PICK instead ([`Window::vn_insert_pick`]).
    vn_pick_every_box: bool,
    /// vue-native fork: see [`Window::set_vn_hit_refiner`].
    vn_hit_refiner: Option<VnHitRefiner>,
    external_drop: Option<
        fn(&FileDropEvent, &crate::DragOffer, &mut Window, &mut App) -> crate::DropOperation,
    >,
    // Optional modal input interception, e.g. an external element inspector.
    input_interceptor: Option<Rc<dyn Fn(&PlatformInput, &mut Window, &mut App) -> bool>>,
    /// vue-native fork: see [`Window::vn_key_event_seq`].
    vn_key_event_seq: u64,
    /// vue-native fork: [`Window::vn_lock_pointer`]'s mode and the position mouse events hold at.
    vn_pointer_lock: Option<(VnPointerLock, Point<Pixels>)>,
    /// vue-native fork: the last mouse move's position as delivered, before a lock pinned it.
    vn_raw_mouse_position: Option<Point<Pixels>>,
    /// vue-native fork: see [`Window::vn_mouse_movement`].
    vn_mouse_movement: Point<Pixels>,
    /// vue-native fork: see [`Window::vn_pen`].
    vn_pen: Option<crate::PenInput>,
    /// vue-native fork: see [`Window::set_vn_touch_handler`].
    vn_touch_handler: Option<VnTouchHandler>,
    /// vue-native fork: see [`Window::vn_touch_mouse`].
    vn_touch_mouse: bool,
    /// vue-native fork: see [`Window::vn_cancel_press`].
    vn_cancelling_press: bool,
    pub(crate) content_mask_stack: Vec<ContentMask<Pixels>>,
    /// vue-native fork: the `clip-path` shapes in force that are no rounded
    /// rectangle, innermost first ([`Window::vn_with_clip_shape`]). A hitbox
    /// and a deferred draw take it as they take the content mask.
    pub(crate) vn_clip_stack: Option<Arc<crate::VnClipNode>>,
    /// vue-native fork: every capture drawn and not forgotten, with the
    /// pixels its snapshot covers ([Window::vn_with_capture]).
    vn_capture_records: FxHashMap<u64, (crate::VnCaptureInfo, Bounds<ScaledPixels>)>,
    pub(crate) requested_autoscroll: Option<Bounds<Pixels>>,
    /// The [`TextInputConfiguration`] most recently forwarded to the platform
    /// window, so that only actual changes are forwarded (reconfiguring a live
    /// input session can restart the IME connection).
    last_text_input_configuration: Option<TextInputConfiguration>,
    focused_text_input: Option<FocusId>,
    pub(crate) image_cache_stack: Vec<AnyImageCache>,
    pub(crate) rendered_frame: Frame,
    pub(crate) next_frame: Frame,
    next_hitbox_id: HitboxId,
    native_views: Vec<std::rc::Weak<NativeViewState>>,
    next_native_view_id: u64,
    pub(crate) next_tooltip_id: TooltipId,
    pub(crate) tooltip_bounds: Option<TooltipBounds>,
    pub(crate) next_frame_callbacks: Rc<RefCell<Vec<FrameCallback>>>,
    /// Whether a queued next-frame callback asked for a frame (passive ones do
    /// not; see [`Window::on_next_frame_passive`]).
    pub(crate) next_frame_wanted: Rc<Cell<bool>>,
    pub(crate) dirty_views: FxHashSet<EntityId>,
    focus_listeners: SingleSubscriberSet<AnyWindowFocusListener>,
    pub(crate) focus_lost_listeners: SingleSubscriberSet<AnyObserver>,
    focus_lost_path: SmallVec<[FocusId; 8]>,
    default_prevented: bool,
    mouse_position: Point<Pixels>,
    mouse_hit_test: HitTest,
    modifiers: Modifiers,
    capslock: Capslock,
    scale_factor: f32,
    pub(crate) bounds_observers: SingleSubscriberSet<AnyObserver>,
    appearance: WindowAppearance,
    pub(crate) appearance_observers: SingleSubscriberSet<AnyObserver>,
    pub(crate) button_layout_observers: SingleSubscriberSet<AnyObserver>,
    active: Rc<Cell<bool>>,
    /// vue-native fork: [`Window::set_assume_active`].
    assume_active: bool,
    visibility: WindowVisibility,
    pub(crate) visibility_observers:
        SingleSubscriberSet<Box<dyn FnMut(WindowVisibility, &mut Window, &mut App) -> bool>>,
    hovered: Rc<Cell<bool>>,
    /// vue-native fork: is the pointer in this window, as far as the input
    /// gpui has seen says? Until it is, `mouse_position` is only where the OS
    /// cursor projects onto the client area (`Window::new` and
    /// `bounds_changed` read it from the platform). The cursor may be over
    /// another window that covers this one, or the position may be stale
    /// since the pointer left. No hitbox counts as hovered while this is
    /// false ([`HitboxId::is_hovered`]). The hit test itself is kept, because
    /// the platform's window-control hit test (`WM_NCHITTEST`) reads it.
    ///
    /// Any pointer input dispatched to the window sets it, a synthesized
    /// one included (a test harness or devtools moving the pointer means it).
    /// `MouseExited`, a file drag leaving, and the platform's hover-status
    /// change to false clear it. It starts as the platform's `is_hovered()`.
    pointer_inside: bool,
    vn_effect_pointer: VnEffectPointer,
    /// vue-native fork: the identity of the element whose style paints next,
    /// which keys an `[SkHistory]` effect's state; 0 when it has none.
    vn_effect_element: u64,
    /// vue-native fork: per element and effect, how far its `[SkAnimated]`
    /// speed has advanced it ([`VnEffectPhase`]).
    vn_effect_phases: FxHashMap<u64, VnEffectPhase>,
    // All reduced-cadence effects in this window share one timer.
    vn_effect_ticks: FxHashMap<EntityId, Instant>,
    vn_effect_wakeup: Option<(Instant, Task<()>)>,
    /// vue-native fork: the scope a draw deferred now goes to, while
    /// prepainting.
    vn_defer_scope: Option<VnDeferScope>,
    /// vue-native fork: the scopes whose content painted their draws this
    /// frame.
    vn_scopes_painted: FxHashSet<u64>,
    pub(crate) needs_present: Rc<Cell<bool>>,
    /// The rendered scene's [`Scene::animation_frame_interval`]. While it is
    /// `Some`, the scene must keep being presented even when nothing is redrawn.
    scene_animation_interval: Rc<Cell<Option<Duration>>>,
    /// Tracks recent input event timestamps to determine if input is arriving at a high rate.
    /// Used to selectively enable VRR optimization only when input rate exceeds 60fps.
    pub(crate) input_rate_tracker: Rc<RefCell<InputRateTracker>>,
    #[cfg(feature = "profiler")]
    pub(crate) window_profiler: profiler::WindowProfiler,
    last_input_modality: InputModality,
    touch_gestures: TouchGestureRecognizer,
    touch_prediction_enabled: bool,
    long_press_timer: Option<Task<()>>,
    long_press_capture: Option<EntityId>,
    vn_text_settle: crate::text_system::TextSettle,
    vn_text_settle_timer: Option<Task<()>>,
    pub(crate) refreshing: bool,
    pub(crate) activation_observers: SingleSubscriberSet<AnyObserver>,
    pub(crate) focus: Option<FocusId>,
    focus_enabled: bool,
    /// Incremented every time focus moves. Used to invalidate a
    /// pending keyboard activation state when focus changes.
    pub(crate) focus_generation: u64,
    pending_input: Option<PendingInput>,
    pending_modifier: ModifierState,
    pub(crate) pending_input_observers: SingleSubscriberSet<AnyObserver>,
    prompt: Option<RenderablePromptHandle>,
    pub(crate) client_inset: Option<Pixels>,
    /// The hitbox that has captured the pointer, if any.
    /// While captured, mouse events route to this hitbox regardless of hit testing.
    captured_hitbox: Option<HitboxId>,
    #[cfg(any(feature = "inspector", debug_assertions))]
    inspector: Option<Entity<Inspector>>,
    #[cfg(feature = "profiler")]
    debug_frame_overlay: crate::debug_overlay::DebugFrameOverlay,
    pub(crate) a11y: A11y,
}

#[derive(Clone, Debug, Default)]
struct ModifierState {
    modifiers: Modifiers,
    saw_other_input: bool,
}

/// Tracks input event timestamps to determine if input is arriving at a high rate.
/// Used for selective VRR (Variable Refresh Rate) optimization.
#[derive(Clone, Debug)]
pub(crate) struct InputRateTracker {
    timestamps: Vec<Instant>,
    window: Duration,
    inputs_per_second: u32,
    sustain_until: Instant,
    sustain_duration: Duration,
}

const FRAME_INTERVAL_TOLERANCE: Duration = Duration::from_millis(1);

/// Keeps throttled frames on a stable cadence despite callback delivery jitter.
#[derive(Default)]
struct FramePacer {
    last_frame: Option<Instant>,
}

impl FramePacer {
    fn should_defer(&mut self, now: Instant, minimum_interval: Option<Duration>) -> bool {
        if let Some(interval) = minimum_interval
            && let Some(last_frame) = self.last_frame
        {
            let deadline = last_frame + interval;
            if now + FRAME_INTERVAL_TOLERANCE < deadline {
                return true;
            }
            // Correct small dispatch delays without shifting subsequent deadlines,
            // but bound the correction to a quarter interval. Larger delays restart
            // the cadence so recovery cannot produce closely spaced catch-up frames.
            self.last_frame = Some(if now.saturating_duration_since(deadline) <= interval / 4 {
                deadline
            } else {
                now
            });
        } else {
            self.last_frame = Some(now);
        }
        false
    }
}

fn minimum_frame_interval(
    should_throttle: bool,
    inactive_without_high_rate_input: bool,
    inactive_frame_interval: Option<Duration>,
    low_power_frame_interval: Option<Duration>,
    thermal_frame_interval: Option<Duration>,
    thermal_state: ThermalState,
    power_mode: crate::PowerMode,
) -> Option<Duration> {
    if !should_throttle {
        return None;
    }

    [
        inactive_frame_interval.filter(|_| inactive_without_high_rate_input),
        low_power_frame_interval.filter(|_| power_mode == crate::PowerMode::LowPower),
        thermal_frame_interval.filter(|_| {
            matches!(
                thermal_state,
                ThermalState::Critical | ThermalState::Serious
            )
        }),
    ]
    .into_iter()
    .flatten()
    .max()
}

impl Default for InputRateTracker {
    fn default() -> Self {
        Self {
            timestamps: Vec::new(),
            window: Duration::from_millis(100),
            inputs_per_second: 60,
            sustain_until: Instant::now(),
            sustain_duration: Duration::from_secs(1),
        }
    }
}

impl InputRateTracker {
    pub fn record_input(&mut self) {
        let now = Instant::now();
        self.timestamps.push(now);
        self.prune_old_timestamps(now);

        let min_events = self.inputs_per_second as u128 * self.window.as_millis() / 1000;
        if self.timestamps.len() as u128 >= min_events {
            self.sustain_until = now + self.sustain_duration;
        }
    }

    pub fn is_high_rate(&self) -> bool {
        Instant::now() < self.sustain_until
    }

    fn prune_old_timestamps(&mut self, now: Instant) {
        self.timestamps
            .retain(|&t| now.duration_since(t) <= self.window);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DrawPhase {
    None,
    Prepaint,
    Paint,
    Focus,
}

pub(crate) const PENDING_INPUT_TIMEOUT: Duration = Duration::from_secs(1);

/// Pending input for a potential multi-stroke key binding.
pub struct PendingInputStatus<'a> {
    keystrokes: &'a [Keystroke],
    timeout: Option<PendingInputTimeoutStatus>,
}

impl<'a> PendingInputStatus<'a> {
    /// Returns the keystrokes entered so far.
    pub fn keystrokes(&self) -> &'a [Keystroke] {
        self.keystrokes
    }

    /// Returns the timeout state for flushing this input, if it needs a timeout.
    pub fn timeout(&self) -> Option<PendingInputTimeoutStatus> {
        self.timeout
    }
}

/// The timeout state for pending input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PendingInputTimeoutStatus {
    duration: Duration,
    remaining: Duration,
    started_at: Option<Instant>,
    paused: bool,
}

impl PendingInputTimeoutStatus {
    /// Returns the full timeout duration.
    pub fn duration(&self) -> Duration {
        self.duration
    }

    /// Returns the duration remaining before pending input is flushed.
    pub fn remaining(&self, cx: &App) -> Duration {
        self.started_at
            .map(|started_at| {
                self.remaining
                    .saturating_sub(cx.background_executor().now() - started_at)
            })
            .unwrap_or(self.remaining)
    }

    /// Returns whether the timeout is paused.
    pub fn is_paused(&self) -> bool {
        self.paused
    }
}

#[derive(Debug)]
struct PendingInputTimeout {
    duration: Duration,
    remaining: Duration,
    state: PendingInputTimeoutState,
}

#[derive(Debug)]
enum PendingInputTimeoutState {
    Running { started_at: Instant, task: Task<()> },
    Paused { pause: PendingInputTimeoutPause },
}

#[derive(Debug)]
struct PendingInputTimeoutPause {
    owner_id: EntityId,
    _release_subscription: Subscription,
}

impl PendingInputTimeout {
    fn is_paused(&self) -> bool {
        matches!(&self.state, PendingInputTimeoutState::Paused { .. })
    }

    fn pause(&mut self, pause: PendingInputTimeoutPause, now: Instant) -> bool {
        match std::mem::replace(&mut self.state, PendingInputTimeoutState::Paused { pause }) {
            PendingInputTimeoutState::Running { started_at, task } => {
                self.remaining = self.remaining.saturating_sub(now - started_at);
                drop(task);
                true
            }
            previous_state @ PendingInputTimeoutState::Paused { .. } => {
                self.state = previous_state;
                false
            }
        }
    }

    fn pause_owner_id(&self) -> Option<EntityId> {
        match &self.state {
            PendingInputTimeoutState::Running { .. } => None,
            PendingInputTimeoutState::Paused { pause } => Some(pause.owner_id),
        }
    }

    fn resume(&mut self, owner_id: EntityId, started_at: Instant, task: Task<()>) -> bool {
        match std::mem::replace(
            &mut self.state,
            PendingInputTimeoutState::Running { started_at, task },
        ) {
            PendingInputTimeoutState::Paused { pause } if pause.owner_id == owner_id => true,
            previous_state => {
                self.state = previous_state;
                false
            }
        }
    }

    fn reset_duration(&mut self, duration: Duration) {
        self.duration = duration;
        self.remaining = duration;
    }

    fn status(&self) -> PendingInputTimeoutStatus {
        let (started_at, paused) = match &self.state {
            PendingInputTimeoutState::Running { started_at, .. } => (Some(*started_at), false),
            PendingInputTimeoutState::Paused { .. } => (None, true),
        };
        PendingInputTimeoutStatus {
            duration: self.duration,
            remaining: self.remaining,
            started_at,
            paused,
        }
    }
}

#[derive(Default, Debug)]
struct PendingInput {
    keystrokes: SmallVec<[Keystroke; 1]>,
    key_events: SmallVec<[Option<KeyDownEvent>; 1]>,
    focus: Option<FocusId>,
    timeout: Option<PendingInputTimeout>,
}

pub(crate) struct ElementStateBox {
    pub(crate) inner: Box<dyn Any>,
    #[cfg(debug_assertions)]
    pub(crate) type_name: &'static str,
}

fn default_bounds(
    active_window_bounds: Option<WindowBounds>,
    display: Option<&dyn PlatformDisplay>,
) -> WindowBounds {
    const CASCADE_OFFSET: f32 = 25.0;

    let default_placement = || Bounds::new(point(px(0.), px(0.)), DEFAULT_WINDOW_SIZE);

    // Use visible_bounds to exclude taskbar/dock areas
    let display_bounds = display
        .map(|d| d.visible_bounds())
        .unwrap_or_else(default_placement);

    let (
        Bounds {
            origin: base_origin,
            size: base_size,
        },
        window_bounds_ctor,
    ): (_, fn(Bounds<Pixels>) -> WindowBounds) = match active_window_bounds {
        Some(bounds) => match bounds {
            WindowBounds::Windowed(bounds) => (bounds, WindowBounds::Windowed),
            WindowBounds::Maximized(bounds) => (bounds, WindowBounds::Maximized),
            WindowBounds::Fullscreen(bounds) => (bounds, WindowBounds::Fullscreen),
        },
        None => (
            display
                .map(|d| d.default_bounds())
                .unwrap_or_else(default_placement),
            WindowBounds::Windowed,
        ),
    };

    let cascade_offset = point(px(CASCADE_OFFSET), px(CASCADE_OFFSET));
    let proposed_origin = base_origin + cascade_offset;
    let proposed_bounds = Bounds::new(proposed_origin, base_size);

    let display_right = display_bounds.origin.x + display_bounds.size.width;
    let display_bottom = display_bounds.origin.y + display_bounds.size.height;
    let window_right = proposed_bounds.origin.x + proposed_bounds.size.width;
    let window_bottom = proposed_bounds.origin.y + proposed_bounds.size.height;

    let fits_horizontally = window_right <= display_right;
    let fits_vertically = window_bottom <= display_bottom;

    let final_origin = match (fits_horizontally, fits_vertically) {
        (true, true) => proposed_origin,
        (false, true) => point(display_bounds.origin.x, base_origin.y),
        (true, false) => point(base_origin.x, display_bounds.origin.y),
        (false, false) => display_bounds.origin,
    };
    window_bounds_ctor(Bounds::new(final_origin, base_size))
}

/// Windows sends `WM_SIZE`/`WM_MOVE` synchronously from `SetWindowPos` and the other calls that
/// move or size a window, so a report can arrive while App is borrowed by the code that made that
/// call. It then runs on the next foreground turn rather than being dropped.
fn report_bounds_changed(
    handle: AnyWindowHandle,
    cx: &mut crate::AsyncApp,
    deferred: &Rc<Cell<bool>>,
    what: &'static str,
) {
    let borrowed = cx.app.upgrade().is_some_and(|app| app.is_borrowed());
    if !borrowed {
        handle
            .update(cx, |_, window, cx| window.bounds_changed(cx))
            .with_context(|| format!("handling {what} for window {:?}", handle.window_id()))
            .log_err();
        return;
    }
    if deferred.replace(true) {
        return;
    }
    let deferred = deferred.clone();
    let mut cx = cx.clone();
    cx.foreground_executor()
        .clone()
        .spawn(async move {
            deferred.set(false);
            // Fails only when the window closed meanwhile; then there is nothing to report.
            handle
                .update(&mut cx, |_, window, cx| window.bounds_changed(cx))
                .ok();
        })
        .detach();
}

impl Window {
    pub(crate) fn new(
        handle: AnyWindowHandle,
        options: WindowOptions,
        cx: &mut App,
    ) -> Result<Self> {
        let WindowOptions {
            window_bounds,
            titlebar,
            focus,
            show,
            kind,
            is_movable,
            app_owns_titlebar_drag,
            inactive_frame_interval,
            low_power_frame_interval,
            thermal_frame_interval,
            is_resizable,
            is_minimizable,
            display_id,
            window_background,
            app_id,
            window_min_size,
            window_decorations,
            #[cfg_attr(
                not(any(target_os = "linux", target_os = "freebsd")),
                allow(unused_variables)
            )]
            icon,
            #[cfg_attr(not(target_os = "macos"), allow(unused_variables))]
            tabbing_identifier,
            #[cfg_attr(not(target_os = "macos"), allow(unused_variables))]
            use_display_p3,
            #[cfg_attr(not(target_os = "macos"), allow(unused_variables))]
            low_latency_surface,
            #[cfg_attr(not(target_os = "macos"), allow(unused_variables))]
            nonactivating_panel,
        } = options;

        let initial_window_title = titlebar
            .as_ref()
            .and_then(|titlebar| titlebar.title.clone());

        let active_window_placement = cx.active_window_placement();
        // Explicit bounds only make sense on the display they were computed for.
        let target_display_id = display_id.or_else(|| {
            active_window_placement
                .filter(|_| window_bounds.is_none())
                .and_then(|(display_id, _)| display_id)
        });
        let display = target_display_id
            .and_then(|display_id| cx.find_display(display_id))
            .or_else(|| cx.primary_display());
        let display_id = display
            .as_ref()
            .map(|display| display.id())
            .or(target_display_id);
        let active_window_bounds = active_window_placement
            .filter(|(active_display_id, _)| *active_display_id == display_id)
            .map(|(_, bounds)| bounds);
        let window_bounds = window_bounds
            .unwrap_or_else(|| default_bounds(active_window_bounds, display.as_deref()));
        let mut platform_window = cx.platform.open_window(
            handle,
            WindowParams {
                bounds: window_bounds.get_bounds(),
                titlebar,
                kind,
                is_movable,
                app_owns_titlebar_drag,
                is_resizable,
                is_minimizable,
                focus,
                show,
                display_id,
                window_min_size,
                app_id: app_id.clone(),
                icon,
                #[cfg(target_os = "macos")]
                tabbing_identifier,
                #[cfg(target_os = "macos")]
                use_display_p3,
                #[cfg(target_os = "macos")]
                low_latency_surface,
                #[cfg(target_os = "macos")]
                nonactivating_panel,
            },
        )?;

        let tab_bar_visible = platform_window.tab_bar_visible();
        SystemWindowTabController::init_visible(cx, tab_bar_visible);
        if let Some(tabs) = platform_window.tabbed_windows() {
            SystemWindowTabController::add_tab(cx, handle.window_id(), tabs);
        }

        let display_id = platform_window.display().map(|display| display.id());
        let sprite_atlas = platform_window.sprite_atlas();
        let mouse_position = platform_window.mouse_position();
        let modifiers = platform_window.modifiers();
        let capslock = platform_window.capslock();
        let content_size = platform_window.content_size();
        let scale_factor = platform_window.scale_factor();
        let appearance = platform_window.appearance();
        let text_system = Rc::new(WindowTextSystem::new(cx.text_system().clone()));
        let invalidator = WindowInvalidator::new(handle.window_id());
        let active = Rc::new(Cell::new(platform_window.is_active()));
        let visibility = platform_window.visibility();
        #[cfg(feature = "profiler")]
        profiler::journal::record_window_visibility(handle.window_id(), visibility);
        let hovered = Rc::new(Cell::new(platform_window.is_hovered()));
        let needs_present = Rc::new(Cell::new(false));
        let scene_animation_interval = Rc::new(Cell::new(None::<Duration>));
        let next_frame_callbacks: Rc<RefCell<Vec<FrameCallback>>> = Default::default();
        let next_frame_wanted: Rc<Cell<bool>> = Default::default();
        let input_rate_tracker = Rc::new(RefCell::new(InputRateTracker::default()));

        platform_window
            .request_decorations(window_decorations.unwrap_or(WindowDecorations::Server));
        platform_window.set_background_appearance(window_background);

        match window_bounds {
            WindowBounds::Fullscreen(_) => platform_window.toggle_fullscreen(),
            WindowBounds::Maximized(_) => platform_window.zoom(),
            WindowBounds::Windowed(_) => {}
        }

        let accessibility_force_disabled = cx.accessibility_force_disabled;
        let a11y_active_flag = Arc::new(AtomicBool::new(false));

        #[cfg(not(target_family = "wasm"))]
        if !accessibility_force_disabled {
            let mut initial_root_node = accesskit::Node::new(accesskit::Role::Window);
            if let Some(title) = &initial_window_title {
                initial_root_node.set_label(title.to_string());
            }
            let initial_tree = accesskit::TreeUpdate {
                nodes: vec![(ROOT_NODE_ID, initial_root_node)],
                tree: Some(accesskit::Tree::new(ROOT_NODE_ID)),
                tree_id: accesskit::TreeId::ROOT,
                focus: ROOT_NODE_ID,
            };
            let (activation_sender, activation_receiver) = async_channel::unbounded::<()>();
            let (deactivation_sender, deactivation_receiver) = async_channel::unbounded::<()>();
            let (action_sender, action_receiver) =
                async_channel::unbounded::<accesskit::ActionRequest>();

            platform_window.a11y_init(crate::A11yCallbacks {
                activation: {
                    let active_flag = a11y_active_flag.clone();
                    Box::new(move || {
                        log::info!("Accessibility activated");
                        active_flag.store(true, SeqCst);
                        activation_sender
                            .send_blocking(())
                            .with_context(|| {
                                format!(
                                    "queuing accessibility activation for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                        Some(initial_tree.clone())
                    })
                },
                action: Box::new(move |request| {
                    action_sender
                        .send_blocking(request)
                        .with_context(|| {
                            format!(
                                "queuing accessibility action for window {:?}",
                                handle.window_id()
                            )
                        })
                        .log_err();
                }),
                deactivation: {
                    let active_flag = a11y_active_flag.clone();
                    Box::new(move || {
                        log::info!("Accessibility deactivated");
                        active_flag.store(false, SeqCst);
                        deactivation_sender
                            .send_blocking(())
                            .with_context(|| {
                                format!(
                                    "queuing accessibility deactivation for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    })
                },
            });

            // A11y can be activated at any time, and so we cannot compute a
            // correct `TreeUpdate` on-demand. When this happens, we return a
            // default empty `TreeUpdate`.
            //
            // So we force a new frame, which will then send a correct `TreeUpdate`.
            let mut async_cx = cx.to_async();
            cx.foreground_executor()
                .spawn(async move {
                    while activation_receiver.recv().await.is_ok() {
                        handle
                            .update(&mut async_cx, |_, window, _| window.refresh())
                            .with_context(|| {
                                format!(
                                    "handling accessibility activation for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    }
                })
                .detach();

            let mut async_cx = cx.to_async();
            cx.foreground_executor()
                .spawn(async move {
                    while deactivation_receiver.recv().await.is_ok() {
                        handle
                            .update(&mut async_cx, |_, window, _| window.refresh())
                            .with_context(|| {
                                format!(
                                    "handling accessibility deactivation for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    }
                })
                .detach();

            let mut async_cx = cx.to_async();
            cx.foreground_executor()
                .spawn(async move {
                    while let Ok(request) = action_receiver.recv().await {
                        handle
                            .update(&mut async_cx, |_, window, cx| {
                                window.handle_a11y_action(request, cx);
                            })
                            .with_context(|| {
                                format!(
                                    "handling accessibility action for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    }
                })
                .detach();
        }

        platform_window.on_close(Box::new({
            let window_id = handle.window_id();
            let cx = cx.to_async();
            move || {
                // Native destruction can re-enter while the app is borrowed.
                // Schedule both operations without borrowing the app here.
                cx.spawn(async move |cx| {
                    cx.update(|cx| {
                        // App-driven closure may already have removed the window.
                        if cx.windows.contains_key(window_id) {
                            handle
                                .update(cx, |_, window, _| window.remove_window())
                                .with_context(|| format!("handling close for window {window_id:?}"))
                                .log_err();
                        }
                        SystemWindowTabController::remove_tab(cx, window_id);
                    });
                })
                .detach();
            }
        }));
        platform_window.on_request_frame(Box::new({
            let mut cx = cx.to_async();
            let invalidator = invalidator.clone();
            let active = active.clone();
            let needs_present = needs_present.clone();
            let scene_animation_interval = scene_animation_interval.clone();
            let next_frame_callbacks = next_frame_callbacks.clone();
            let next_frame_wanted = next_frame_wanted.clone();
            let input_rate_tracker = input_rate_tracker.clone();
            let mut deferred_force_render = false;
            let mut frame_pacer = FramePacer::default();
            move |request_frame_options| {
                #[cfg(feature = "profiler")]
                let (_foreground_turn, window_id) = {
                    let foreground_turn = profiler::journal::foreground_turn();
                    let window_id = handle.window_id();
                    profiler::journal::record_platform_signal(profiler::journal::PlatformSignal {
                        window_id,
                        signal_at: request_frame_options.signal_at,
                        handled_at: Instant::now(),
                        source: request_frame_options.signal_source,
                    });
                    (foreground_turn, window_id)
                };
                // This must be checked before accessing App: if this request
                // arrived re-entrantly while a draw is on this thread's stack
                // (e.g. via a nested message pump in the Windows window
                // procedure), drawing would nest draws, and even touching the
                // App would panic on its already-mutable borrow. Skip instead;
                // the platform leaves the window invalidated (or re-invalidates
                // it), so a fresh request arrives once the in-progress draw
                // unwinds. Remember force_render so the deferred frame still
                // bypasses the view cache.
                //
                // Returning here skips `complete_frame`, which on Wayland would
                // stall the window's frame callbacks (no `surface.commit()`) —
                // but calling it would hit the App borrow panic above, and this
                // branch is unreachable there in practice: only Windows pumps
                // platform events (and thus requests frames) mid-draw.
                //
                // vue-native fork: AppKit also requests a frame inside an App
                // update with no draw on the stack: a callback that orders a
                // panel out hands key to its owner, whose `windowDidBecomeKey`
                // asks for an immediate frame synchronously. Nothing re-invalidates
                // the window then, so wake the frame source for the retry.
                if !draw_in_progress() && cx.app.upgrade().is_some_and(|app| app.is_borrowed()) {
                    log::debug!("deferring a frame request made while App is borrowed");
                    deferred_force_render |= request_frame_options.force_render;
                    if invalidator.is_dirty()
                        || next_frame_wanted.get()
                        || scene_animation_interval.get().is_some()
                    {
                        invalidator.wake_platform();
                    }
                    return;
                }
                if draw_in_progress() {
                    log::debug!("deferring re-entrant window draw request");
                    deferred_force_render |= request_frame_options.force_render;
                    #[cfg(feature = "profiler")]
                    profiler::journal::record_reentrant_frame_skipped(window_id, Instant::now());
                    return;
                }
                // Take the deferred flag first: `||` short-circuits, and leaving
                // the flag set when this request already forces a render would
                // force a second, redundant render on the next frame.
                let force_render =
                    mem::take(&mut deferred_force_render) || request_frame_options.force_render;

                let power_state = handle
                    .update(&mut cx, |_, _, cx| (cx.thermal_state(), cx.power_mode()))
                    .with_context(|| {
                        format!(
                            "reading power state for frame request for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();

                // Keep presenting briefly after high-rate input to prevent display
                // underclocking, but subject to the same power limits as redraws.
                let high_rate_input = input_rate_tracker.borrow_mut().is_high_rate();
                // vue-native: only macOS ProMotion underclocks an idle layer. On
                // Windows a present re-renders the whole unchanged scene, so the
                // sustain would cost a full GPU frame per refresh for a second.
                let present_for_high_rate_input = cfg!(target_os = "macos") && high_rate_input;
                let has_next_frame_callbacks = !next_frame_callbacks.borrow().is_empty();
                // vue-native fork: demand that asks the platform for a frame.
                // Passive next-frame callbacks (`Window::on_next_frame_passive`)
                // are paced like any other frame work but never wake the frame
                // source on their own.
                let wants_frame_besides_animation = invalidator.is_dirty()
                    || force_render
                    || next_frame_wanted.get()
                    || request_frame_options.require_presentation
                    || needs_present.get()
                    || present_for_high_rate_input;
                let has_demand_besides_animation =
                    wants_frame_besides_animation || has_next_frame_callbacks;
                let wants_frame =
                    wants_frame_besides_animation || scene_animation_interval.get().is_some();
                let has_frame_demand = wants_frame || has_next_frame_callbacks;

                let should_throttle = !request_frame_options.require_presentation;
                let inactive_without_high_rate_input =
                    should_throttle && !active.get() && !high_rate_input;
                let (thermal_state, power_mode) =
                    power_state.unwrap_or((ThermalState::Nominal, crate::PowerMode::Unknown));
                let min_frame_interval = minimum_frame_interval(
                    should_throttle,
                    inactive_without_high_rate_input,
                    inactive_frame_interval,
                    low_power_frame_interval,
                    thermal_frame_interval,
                    thermal_state,
                    power_mode,
                );
                let animation_frame_interval = scene_animation_interval
                    .get()
                    .filter(|interval| !has_demand_besides_animation && !interval.is_zero());
                let min_frame_interval = min_frame_interval.max(animation_frame_interval);

                let now = Instant::now();
                // Idle display-link ticks must neither consume a frame slot nor
                // wake a demand-driven frame source.
                if has_frame_demand && frame_pacer.should_defer(now, min_frame_interval) {
                    // Don't lose a pending forced render to throttling.
                    deferred_force_render |= force_render;
                    // Passive callbacks alone wait for the next delivered frame.
                    if wants_frame {
                        // Deferred by throttling: ask demand-driven platforms to retry.
                        handle
                            .update(&mut cx, |_, window, _| {
                                // Animation limits only apply without other demand,
                                // so no input or invalidation waits on them.
                                #[cfg(feature = "profiler")]
                                if animation_frame_interval.is_none()
                                    || animation_frame_interval != min_frame_interval
                                {
                                    window.window_profiler.record_frame_throttled();
                                }
                                window.platform_window.schedule_frame();
                            })
                            .with_context(|| {
                                format!(
                                    "rescheduling throttled frame for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                        // The demand is still unserved; platforms that stop
                        // requesting frames for idle windows need a wakeup to retry.
                        invalidator.wake_platform();
                    }
                    #[cfg(feature = "profiler")]
                    profiler::journal::record_frame_skipped(
                        window_id,
                        Instant::now(),
                        if animation_frame_interval.is_some()
                            && animation_frame_interval == min_frame_interval
                        {
                            profiler::journal::FrameSkipReason::AnimationFrameRateLimit
                        } else if inactive_without_high_rate_input
                            && inactive_frame_interval == min_frame_interval
                        {
                            profiler::journal::FrameSkipReason::InactiveFrameRateLimit
                        } else if power_mode == crate::PowerMode::LowPower
                            && low_power_frame_interval == min_frame_interval
                        {
                            profiler::journal::FrameSkipReason::LowPowerFrameRateLimit
                        } else {
                            profiler::journal::FrameSkipReason::ThermalFrameRateLimit
                        },
                    );
                    report_frame(handle.window_id(), now, FrameOutcome::Throttled);
                    return;
                }

                if !next_frame_callbacks.borrow().is_empty() {
                    handle
                        .update(&mut cx, |_, window, cx| {
                            // A native frame request can re-enter while App is borrowed.
                            // Keep the callbacks queued if updating the window fails,
                            // or a self-rescheduling frame pump would be lost forever.
                            window.next_frame_wanted.set(false);
                            for callback in next_frame_callbacks.take() {
                                callback(window, cx);
                            }
                        })
                        .with_context(|| {
                            format!(
                                "running next-frame callbacks for window {:?}",
                                handle.window_id()
                            )
                        })
                        .log_err();
                    if window_closed(&cx, handle.window_id()) {
                        return;
                    }
                }

                let should_draw = invalidator.is_dirty() || force_render;
                let needs_present = request_frame_options.require_presentation
                    || needs_present.get()
                    || scene_animation_interval.get().is_some()
                    || present_for_high_rate_input;
                if should_draw {
                    measure("frame duration", || {
                        handle
                            .update(&mut cx, |_, window, cx| {
                                #[cfg(feature = "profiler")]
                                window
                                    .window_profiler
                                    .record_frame_signal(request_frame_options.signal_at);
                                if force_render {
                                    // Bypass cached view reuse so we don't replay stale
                                    // atlas tile references after a GPU device recovery.
                                    window.refresh();
                                }
                                let arena_clear_needed = window.draw(cx);
                                window.advance_scene_animations(cx);
                                window.present();
                                arena_clear_needed.clear(cx);
                            })
                            .with_context(|| {
                                format!(
                                    "drawing and presenting frame for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    })
                } else if needs_present {
                    handle
                        .update(&mut cx, |_, window, cx| {
                            window.advance_scene_animations(cx);
                            window.present();
                        })
                        .with_context(|| {
                            format!("presenting frame for window {:?}", handle.window_id())
                        })
                        .log_err();
                }
                if window_closed(&cx, handle.window_id()) {
                    return;
                }

                handle
                    .update(&mut cx, |_, window, _| {
                        if window.invalidator.is_dirty()
                            || window.next_frame_wanted.get()
                            || window.scene_animation_interval.get().is_some()
                        {
                            window.platform_window.schedule_frame();
                        }
                    })
                    .with_context(|| {
                        format!(
                            "scheduling follow-up frame for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();

                // Platforms that stop requesting frames for idle windows only
                // deliver another request after a wakeup. If demand remains
                // after this frame (the window was re-invalidated mid-draw, or
                // animations scheduled next-frame callbacks), re-arm the frame
                // source explicitly. Passive callbacks are not demand.
                if invalidator.is_dirty()
                    || next_frame_wanted.get()
                    || scene_animation_interval.get().is_some()
                {
                    invalidator.wake_platform();
                }
                #[cfg(feature = "profiler")]
                if !should_draw {
                    profiler::journal::record_frame_skipped(
                        window_id,
                        Instant::now(),
                        profiler::journal::FrameSkipReason::NoRenderNeeded,
                    );
                }
                if should_draw {
                    report_frame(handle.window_id(), now, FrameOutcome::Drew);
                } else if has_next_frame_callbacks || needs_present {
                    report_frame(handle.window_id(), now, FrameOutcome::NoDraw);
                }
            }
        }));
        invalidator.set_platform_waker(platform_window.frame_waker());
        let surface_frame_waker = platform_window.surface_frame_waker(Box::new({
            let invalidator = invalidator.clone();
            move || invalidator.set_dirty(true)
        }));
        platform_window.on_visual_viewport_changed(Box::new({
            let mut cx = cx.to_async();
            move || {
                handle
                    .update(&mut cx, |_, window, _| window.refresh())
                    .with_context(|| {
                        format!(
                            "handling visual viewport change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_insets_changed(Box::new({
            let mut cx = cx.to_async();
            move |_| {
                handle
                    .update(&mut cx, |_, window, _| window.refresh())
                    .with_context(|| {
                        format!("handling insets change for window {:?}", handle.window_id())
                    })
                    .log_err();
            }
        }));
        // One deferred report covers both: `bounds_changed` reads the bounds when it runs.
        let bounds_deferred = Rc::new(Cell::new(false));
        platform_window.on_resize(Box::new({
            let mut cx = cx.to_async();
            let deferred = bounds_deferred.clone();
            move |_, _| report_bounds_changed(handle, &mut cx, &deferred, "resize")
        }));
        platform_window.on_moved(Box::new({
            let mut cx = cx.to_async();
            let deferred = bounds_deferred;
            move || report_bounds_changed(handle, &mut cx, &deferred, "move")
        }));
        platform_window.on_display_changed(Box::new({
            let cx = cx.to_async();
            move || cx.update(|cx| Window::display_changed(handle, cx))
        }));
        platform_window.on_appearance_changed(Box::new({
            let cx = cx.to_async();
            let foreground_executor = cx.foreground_executor().clone();
            move || {
                let mut cx = cx.clone();
                // Defer the update because changing the AppKit appearance may
                // synchronously invoke this callback while App is already borrowed.
                foreground_executor
                    .spawn(async move {
                        handle
                            .update(&mut cx, |_, window, cx| window.appearance_changed(cx))
                            .with_context(|| {
                                format!(
                                    "handling appearance change for window {:?}",
                                    handle.window_id()
                                )
                            })
                            .log_err();
                    })
                    .detach();
            }
        }));
        platform_window.on_button_layout_changed(Box::new({
            let mut cx = cx.to_async();
            move || {
                handle
                    .update(&mut cx, |_, window, cx| window.button_layout_changed(cx))
                    .with_context(|| {
                        format!(
                            "handling button layout change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_active_status_change(Box::new({
            let mut cx = cx.to_async();
            move |active| {
                handle
                    .update(&mut cx, |_, window, cx| {
                        // vue-native fork: an assumed-active window keeps
                        // reading as active whatever the OS says
                        // (`Window::set_assume_active`).
                        if window.assume_active {
                            return;
                        }
                        window.active.set(active);
                        window.modifiers = window.platform_window.modifiers();
                        window.capslock = window.platform_window.capslock();
                        window
                            .activation_observers
                            .clone()
                            .retain(|callback| callback(window, cx));

                        window.bounds_changed(cx);
                        window.refresh();

                        SystemWindowTabController::update_last_active(cx, window.handle.id);
                    })
                    .with_context(|| {
                        format!(
                            "handling active status change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_visibility_change(Box::new({
            let mut cx = cx.to_async();
            move |_| {
                handle
                    .update(&mut cx, |_, window, cx| {
                        window.refresh_visibility(cx);
                    })
                    .with_context(|| {
                        format!(
                            "handling visibility change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_hover_status_change(Box::new({
            let mut cx = cx.to_async();
            move |active| {
                handle
                    .update(&mut cx, |_, window, cx| {
                        window.hovered.set(active);
                        let was_inside = std::mem::replace(&mut window.pointer_inside, active);
                        window
                            .vn_effect_pointer
                            .update(was_inside, active, false, cx);
                        window.refresh();
                    })
                    .with_context(|| {
                        format!(
                            "handling hover status change for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            }
        }));
        platform_window.on_input({
            let mut cx = cx.to_async();
            let deferred_releases = Rc::new(Cell::new(Vec::new()));
            Box::new(move |event| {
                if let PlatformInput::MouseUp(up) = &event
                    && up.click_count == 0
                    && cx.app.upgrade().is_some_and(|app| app.is_borrowed())
                {
                    // Capture can change synchronously while another window is updating the App.
                    let mut releases = deferred_releases.take();
                    let schedule = releases.is_empty();
                    releases.push(up.clone());
                    deferred_releases.set(releases);
                    if schedule {
                        let pending = deferred_releases.clone();
                        let mut cx = cx.clone();
                        cx.foreground_executor()
                            .clone()
                            .spawn(async move {
                                // A native modal loop can pump the executor before the App borrow ends.
                                while cx.app.upgrade().is_some_and(|app| app.is_borrowed()) {
                                    cx.background_executor()
                                        .timer(Duration::from_millis(16))
                                        .await;
                                }
                                let _ = handle.update(&mut cx, |_, window, cx| {
                                    window.dispatch_cancelled_releases(&pending, cx);
                                });
                            })
                            .detach();
                    }
                    return DispatchEventResult::default();
                }
                handle
                    .update(&mut cx, |_, window, cx| {
                        window.dispatch_cancelled_releases(&deferred_releases, cx);
                        window.dispatch_event(event, cx)
                    })
                    .with_context(|| {
                        format!("dispatching input for window {:?}", handle.window_id())
                    })
                    .log_err()
                    .unwrap_or(DispatchEventResult::default())
            })
        });
        platform_window.on_hit_test_window_control_at({
            let mut cx = cx.to_async();
            Box::new(move |position| {
                handle
                    .update(&mut cx, |_, window, _cx| {
                        // WM_NCHITTEST precedes the next mouse-move and can run
                        // after a cached repaint. The previous input's hit set
                        // may name another point/frame, or be narrowed to a DOM
                        // event path; it is not a native caption hit test.
                        let position =
                            position.unwrap_or_else(|| window.platform_window.mouse_position());
                        window.window_control_area_at(position)
                    })
                    .with_context(|| {
                        format!(
                            "hit-testing window controls for window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err()
                    .unwrap_or(None)
            })
        });
        platform_window.on_hit_test_native_view({
            let mut cx = cx.to_async();
            Box::new(move |position| {
                // The platform can ask while this window is already being
                // updated, in which case the event stays with GPUI.
                handle
                    .update(&mut cx, |_, window, _| {
                        window.hit_test_native_view(position)
                    })
                    .ok()
                    .flatten()
            })
        });
        platform_window.on_key_down_before_native_view({
            let mut cx = cx.to_async();
            Box::new(move |event| {
                handle
                    .update(&mut cx, |_, window, cx| {
                        window.dispatch_key_down_before_native_view(event, cx)
                    })
                    .unwrap_or(false)
            })
        });
        platform_window.on_native_view_focused({
            let mut cx = cx.to_async();
            Box::new(move |id| {
                handle
                    .update(&mut cx, |_, window, cx| window.focus_native_view(id, cx))
                    .with_context(|| {
                        format!("focusing a native view in window {:?}", handle.window_id())
                    })
                    .log_err();
            })
        });
        platform_window.on_move_tab_to_new_window({
            let mut cx = cx.to_async();
            Box::new(move || {
                handle
                    .update(&mut cx, |_, _window, cx| {
                        SystemWindowTabController::move_tab_to_new_window(cx, handle.window_id());
                    })
                    .with_context(|| {
                        format!(
                            "moving tab to new window from window {:?}",
                            handle.window_id()
                        )
                    })
                    .log_err();
            })
        });
        platform_window.on_merge_all_windows({
            let mut cx = cx.to_async();
            Box::new(move || {
                handle
                    .update(&mut cx, |_, _window, cx| {
                        SystemWindowTabController::merge_all_windows(cx, handle.window_id());
                    })
                    .with_context(|| {
                        format!("merging all windows into window {:?}", handle.window_id())
                    })
                    .log_err();
            })
        });
        platform_window.on_select_next_tab({
            let mut cx = cx.to_async();
            Box::new(move || {
                handle
                    .update(&mut cx, |_, _window, cx| {
                        SystemWindowTabController::select_next_tab(cx, handle.window_id());
                    })
                    .with_context(|| {
                        format!("selecting next tab for window {:?}", handle.window_id())
                    })
                    .log_err();
            })
        });
        platform_window.on_select_previous_tab({
            let mut cx = cx.to_async();
            Box::new(move || {
                handle
                    .update(&mut cx, |_, _window, cx| {
                        SystemWindowTabController::select_previous_tab(cx, handle.window_id())
                    })
                    .with_context(|| {
                        format!("selecting previous tab for window {:?}", handle.window_id())
                    })
                    .log_err();
            })
        });
        platform_window.on_toggle_tab_bar({
            let mut cx = cx.to_async();
            Box::new(move || {
                handle
                    .update(&mut cx, |_, window, cx| {
                        let tab_bar_visible = window.platform_window.tab_bar_visible();
                        SystemWindowTabController::set_visible(cx, tab_bar_visible);
                    })
                    .with_context(|| {
                        format!("toggling tab bar for window {:?}", handle.window_id())
                    })
                    .log_err();
            })
        });

        if let Some(app_id) = app_id {
            platform_window.set_app_id(&app_id);
        }

        platform_window.map_window().unwrap();

        Ok(Window {
            handle,
            invalidator,
            surface_frame_waker,
            removed: false,
            platform_window,
            display_id,
            display_observers: SingleSubscriberSet::new(),
            is_resizable,
            is_minimizable,
            last_window_bounds: window_bounds,
            sprite_atlas,
            text_system,
            text_rendering_mode: cx.text_rendering_mode.clone(),
            rem_size: px(16.),
            rem_size_override_stack: SmallVec::new(),
            viewport_size: content_size,
            layout_engine: Some(TaffyLayoutEngine::new()),
            root: None,
            element_id_stack: ElementIdStack::default(),
            text_style_stack: Vec::new(),
            rendered_entity_stack: Vec::new(),
            element_offset_stack: Vec::new(),
            content_mask_stack: Vec::new(),
            vn_clip_stack: None,
            vn_capture_records: FxHashMap::default(),
            element_opacity: 1.0,
            vn_light_limit: None,
            vn_light_base: None,
            vn_light_scoped: false,
            vn_group_opacity: 1.0,
            element_image_tint: Hsla::transparent_black(),
            element_image_headroom: (1.0, false),
            vn_frames_submitted: 0,
            vn_on_frame_submitted: None,
            element_transform: TransformationMatrix::unit(),
            vn_hitbox_tag: 0,
            vn_tag_fresh: false,
            vn_tag_transform: None,
            vn_tag_every_hitbox: false,
            vn_pick_every_box: false,
            vn_hit_refiner: None,
            external_drop: None,
            input_interceptor: None,
            vn_key_event_seq: 0,
            vn_pointer_lock: None,
            vn_raw_mouse_position: None,
            vn_mouse_movement: Point::default(),
            vn_pen: None,
            vn_touch_handler: None,
            vn_touch_mouse: false,
            vn_cancelling_press: false,
            requested_autoscroll: None,
            last_text_input_configuration: None,
            focused_text_input: None,
            rendered_frame: Frame::new(DispatchTree::new(cx.keymap.clone(), cx.actions.clone())),
            next_frame: Frame::new(DispatchTree::new(cx.keymap.clone(), cx.actions.clone())),
            next_frame_callbacks,
            next_frame_wanted,
            next_hitbox_id: HitboxId(0),
            native_views: Vec::new(),
            next_native_view_id: 0,
            next_tooltip_id: TooltipId::default(),
            tooltip_bounds: None,
            dirty_views: FxHashSet::default(),
            focus_listeners: SingleSubscriberSet::new(),
            focus_lost_listeners: SingleSubscriberSet::new(),
            focus_lost_path: SmallVec::new(),
            default_prevented: true,
            mouse_position,
            mouse_hit_test: HitTest::default(),
            modifiers,
            capslock,
            scale_factor,
            bounds_observers: SingleSubscriberSet::new(),
            appearance,
            appearance_observers: SingleSubscriberSet::new(),
            button_layout_observers: SingleSubscriberSet::new(),
            active,
            assume_active: false,
            visibility,
            visibility_observers: SingleSubscriberSet::new(),
            vn_effect_pointer: VnEffectPointer::new(hovered.get()),
            vn_effect_element: 0,
            vn_effect_phases: FxHashMap::default(),
            vn_effect_ticks: FxHashMap::default(),
            vn_effect_wakeup: None,
            vn_defer_scope: None,
            vn_scopes_painted: FxHashSet::default(),
            pointer_inside: hovered.get(),
            hovered,
            needs_present,
            scene_animation_interval,
            input_rate_tracker,
            #[cfg(feature = "profiler")]
            window_profiler: profiler::WindowProfiler::new(handle.window_id())?,
            last_input_modality: InputModality::Mouse,
            touch_gestures: TouchGestureRecognizer::new(
                cx.platform
                    .gestures()
                    .map_or_else(GestureTuning::default, |gestures| gestures.tuning()),
            ),
            touch_prediction_enabled: true,
            long_press_timer: None,
            long_press_capture: None,
            vn_text_settle: Default::default(),
            vn_text_settle_timer: None,
            refreshing: false,
            activation_observers: SingleSubscriberSet::new(),
            focus: None,
            focus_enabled: true,
            focus_generation: 0,
            pending_input: None,
            pending_modifier: ModifierState::default(),
            pending_input_observers: SingleSubscriberSet::new(),
            prompt: None,
            client_inset: None,
            image_cache_stack: Vec::new(),
            captured_hitbox: None,
            #[cfg(any(feature = "inspector", debug_assertions))]
            inspector: None,
            #[cfg(feature = "profiler")]
            debug_frame_overlay: crate::debug_overlay::DebugFrameOverlay::new(),
            a11y: A11y::new(
                a11y_active_flag,
                accessibility_force_disabled,
                initial_window_title,
            ),
        })
    }

    pub(crate) fn new_focus_listener(
        &self,
        value: AnyWindowFocusListener,
    ) -> (Subscription, impl FnOnce() + use<>) {
        self.focus_listeners.insert_pending(value)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[expect(missing_docs)]
pub struct DispatchEventResult {
    pub propagate: bool,
    pub default_prevented: bool,
    /// An installed native drop destination's answer for the platform.
    pub drop_operation: Option<crate::DropOperation>,
}

/// Indicates which region of the window is visible. Content falling outside of this mask will not be
/// rendered.
///
/// vue-native fork: the mask is a ROUNDED rect. All-zero `corner_radii` is the plain rectangle gpui
/// always had, and costs each fragment shader one uniform branch. With radii, every primitive's
/// fragment shader multiplies its coverage by the rounded rect's antialiased SDF
/// (`content_mask_coverage` in each backend), on top of the hardware clip to `bounds`. CSS
/// `overflow` under a `border-radius` is what pushes one ([`crate::Style::overflow_mask`]).
/// [`ContentMask::intersect`] says what nesting two masks keeps exact.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct ContentMask<P: Clone + Debug + Default + PartialEq> {
    /// The bounds
    pub bounds: Bounds<P>,
    /// vue-native fork: each corner's radius, zero for a square corner. Every
    /// primitive carries it right after `bounds`, so the shaders' structs do too.
    pub corner_radii: Corners<P>,
    /// vue-native fork: CSS `corner-shape`, after `corner_radii` in every primitive. A shaped
    /// corner's radius is the outer one of the border its insets describe.
    pub corner_shapes: CornerShapes,
}

impl<P: Clone + Debug + Default + PartialEq> ContentMask<P> {
    /// vue-native fork: a plain rectangular mask.
    pub fn rect(bounds: Bounds<P>) -> Self {
        ContentMask {
            bounds,
            corner_radii: Corners::default(),
            corner_shapes: CornerShapes::default(),
        }
    }

    /// vue-native fork: whether any corner is rounded.
    pub fn is_rounded(&self) -> bool {
        self.corner_radii != Corners::default()
    }
}

impl ContentMask<Pixels> {
    /// Scale the content mask's pixel units by the given scaling factor.
    pub fn scale(&self, factor: f32) -> ContentMask<ScaledPixels> {
        ContentMask {
            bounds: self.bounds.scale(factor),
            corner_radii: self.corner_radii.scale(factor),
            corner_shapes: self.corner_shapes.scale(factor),
        }
    }
}

impl<P> ContentMask<P>
where
    P: Copy
        + Ord
        + Debug
        + Default
        + Add<P, Output = P>
        + Sub<P, Output = P>
        + Div<f32, Output = P>
        + Into<f64>,
{
    /// Intersect the content mask with the given content mask.
    ///
    /// vue-native fork, the rounded corners:
    /// - Two rectangles intersect exactly, as before.
    /// - A corner of the result that is also a corner of one of the masks keeps
    ///   that mask's radius. When both masks have a corner there, the larger
    ///   radius wins. Two corners at one point nest, so the larger radius is the
    ///   smaller region, and that is exact.
    /// - Any other corner of the result is square. That is exact when the
    ///   rounded mask's curve does not reach it: a rect clip inside the curve's
    ///   span, or a scroller inset from its rounded card. Where a rect clip cuts
    ///   through a curve, the cut corner comes out square and shows the sliver
    ///   the curve would have hidden. That is the one approximation; the common
    ///   case, one rounded ancestor around rect clips that fill it or sit
    ///   inside it, is exact.
    pub fn intersect(&self, other: &Self) -> Self {
        let bounds = self.bounds.intersect(&other.bounds);
        if !self.is_rounded() && !other.is_rounded() {
            return ContentMask::rect(bounds);
        }
        let at = |mask: &Self, left: bool, top: bool| {
            let x = if left {
                mask.bounds.left()
            } else {
                mask.bounds.right()
            };
            let y = if top {
                mask.bounds.top()
            } else {
                mask.bounds.bottom()
            };
            (x, y)
        };
        let radius = |left: bool, top: bool, mine: (P, u32), theirs: (P, u32)| {
            let here = at(&ContentMask::rect(bounds), left, top);
            let mine = if at(self, left, top) == here {
                mine
            } else {
                (P::default(), 0)
            };
            let theirs = if at(other, left, top) == here {
                theirs
            } else {
                (P::default(), 0)
            };
            if theirs.0 > mine.0 { theirs } else { mine }
        };
        let (a, b) = (&self.corner_radii, &other.corner_radii);
        let (sa, sb) = (self.corner_shapes.corners(), other.corner_shapes.corners());
        let top_left = radius(
            true,
            true,
            (a.top_left, sa.top_left),
            (b.top_left, sb.top_left),
        );
        let top_right = radius(
            false,
            true,
            (a.top_right, sa.top_right),
            (b.top_right, sb.top_right),
        );
        let bottom_right = radius(
            false,
            false,
            (a.bottom_right, sa.bottom_right),
            (b.bottom_right, sb.bottom_right),
        );
        let bottom_left = radius(
            true,
            false,
            (a.bottom_left, sa.bottom_left),
            (b.bottom_left, sb.bottom_left),
        );
        let corner_radii = Corners {
            top_left: top_left.0,
            top_right: top_right.0,
            bottom_right: bottom_right.0,
            bottom_left: bottom_left.0,
        }
        .clamp_radii_for_quad_size(bounds.size);
        ContentMask {
            bounds,
            corner_radii,
            corner_shapes: CornerShapes {
                top_left: top_left.1,
                top_right: top_right.1,
                bottom_right: bottom_right.1,
                bottom_left: bottom_left.1,
            },
        }
    }

    /// vue-native fork: whether `point` is inside the mask, its rounded
    /// corners included. The hit test asks this, so a click outside a rounded
    /// clip's curve does not reach what the clip hides.
    pub fn contains(&self, point: &Point<P>) -> bool {
        if !self.bounds.contains(point) {
            return false;
        }
        if !self.is_rounded() {
            return true;
        }
        if !self.corner_shapes.is_round() {
            return crate::corner_shape::shaped_rect_sdf(
                *point,
                &self.bounds,
                &self.corner_radii,
                &self.corner_shapes,
            ) <= 0.;
        }
        let b = &self.bounds;
        let r = &self.corner_radii;
        for (radius, cx, cy, left, top) in [
            (
                r.top_left,
                b.left() + r.top_left,
                b.top() + r.top_left,
                true,
                true,
            ),
            (
                r.top_right,
                b.right() - r.top_right,
                b.top() + r.top_right,
                false,
                true,
            ),
            (
                r.bottom_right,
                b.right() - r.bottom_right,
                b.bottom() - r.bottom_right,
                false,
                false,
            ),
            (
                r.bottom_left,
                b.left() + r.bottom_left,
                b.bottom() - r.bottom_left,
                true,
                false,
            ),
        ] {
            let in_x = if left { point.x < cx } else { point.x > cx };
            let in_y = if top { point.y < cy } else { point.y > cy };
            if radius > P::default() && in_x && in_y {
                let (dx, dy): (f64, f64) = ((point.x - cx).into(), (point.y - cy).into());
                let radius: f64 = radius.into();
                return dx * dx + dy * dy <= radius * radius;
            }
        }
        true
    }
}

impl Window {
    fn mark_view_dirty(&mut self, view_id: EntityId) {
        // Mark ancestor views as dirty. If already in the `dirty_views` set, then all its ancestors
        // should already be dirty.
        for view_id in self
            .rendered_frame
            .dispatch_tree
            .view_path_reversed(view_id)
        {
            if !self.dirty_views.insert(view_id) {
                break;
            }
        }
    }

    pub(crate) fn refresh_visibility(&mut self, cx: &mut App) {
        let visibility = self.platform_window.visibility();
        if self.visibility != visibility {
            self.visibility = visibility;
            #[cfg(feature = "profiler")]
            profiler::journal::record_window_visibility(self.handle.window_id(), visibility);
            self.visibility_observers
                .clone()
                .retain(|callback| callback(visibility, self, cx));
        }
        #[cfg(feature = "profiler")]
        if self.invalidator.is_dirty() || self.needs_present.get() {
            profiler::journal::record_frame_pending(self.handle.window_id(), Instant::now());
        }
    }

    /// This window's part of [`App::debug_state`].
    ///
    /// Values GPUI caches are reported next to what the platform reports now,
    /// so a stale cache shows up as a mismatch.
    pub(crate) fn debug_state(&self) -> serde_json::Value {
        let platform_window = &self.platform_window;
        serde_json::json!({
            "id": self.handle.window_id().as_u64(),
            "title": platform_window.get_title(),
            "bounds": platform_window.bounds(),
            "window_bounds": format!("{:?}", platform_window.window_bounds()),
            "content_size": platform_window.content_size(),
            "viewport_size": self.viewport_size,
            "scale_factor": {
                "cached": self.scale_factor,
                "platform": platform_window.scale_factor(),
            },
            "display_id": {
                "cached": self.display_id.map(u64::from),
                "platform": platform_window.display().map(|display| u64::from(display.id())),
            },
            "active": {
                "cached": self.active.get(),
                "platform": platform_window.is_active(),
            },
            "hovered": {
                "cached": self.hovered.get(),
                "platform": platform_window.is_hovered(),
            },
            "visibility": {
                "cached": format!("{:?}", self.visibility),
                "platform": format!("{:?}", platform_window.visibility()),
            },
            "appearance": {
                "cached": format!("{:?}", self.appearance),
                "platform": format!("{:?}", platform_window.appearance()),
            },
            "is_fullscreen": platform_window.is_fullscreen(),
            "is_maximized": platform_window.is_maximized(),
            "mouse_position": {
                "cached": self.mouse_position,
                "platform": platform_window.mouse_position(),
            },
            "modifiers": {
                "cached": self.modifiers,
                "platform": platform_window.modifiers(),
            },
            "cursor_style": self.rendered_frame.cursor_style(self),
            "frame": {
                "dirty": self.invalidator.is_dirty(),
                "needs_present": self.needs_present.get(),
                "refreshing": self.refreshing,
                "next_frame_callbacks": self.next_frame_callbacks.borrow().len(),
            },
            "gpu": platform_window.gpu_specs(),
            "platform": platform_window.debug_state(),
        })
    }

    /// Whether the platform is presenting this window's frames (see
    /// [`WindowVisibility`]).
    pub fn visibility(&self) -> WindowVisibility {
        self.visibility
    }

    /// Whether frames drawn for this window will be shown.
    ///
    /// This is not the window's shown/hidden state: a shown window that is
    /// fully behind another window, minimized, or on a sleeping display is not
    /// visible here.
    pub fn is_visible(&self) -> bool {
        self.visibility.is_visible()
    }

    /// Registers a callback to be invoked when the window's visibility changes.
    pub fn observe_window_visibility(
        &self,
        mut callback: impl FnMut(WindowVisibility, &mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.visibility_observers
            .insert(Box::new(move |visibility, window, cx| {
                callback(visibility, window, cx);
                true
            }))
    }

    /// Registers a callback to be invoked when the window is activated or
    /// deactivated, without an entity to update (vue-native fork).
    pub fn observe_window_activation(
        &self,
        mut callback: impl FnMut(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.activation_observers
            .insert(Box::new(move |window, cx| {
                callback(window, cx);
                true
            }))
    }

    /// Registers a callback to be invoked when the window appearance changes.
    pub fn observe_window_appearance(
        &self,
        mut callback: impl FnMut(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.appearance_observers
            .insert(Box::new(move |window, cx| {
                callback(window, cx);
                true
            }))
    }

    /// Registers a callback to be invoked when the window button layout changes.
    pub fn observe_button_layout_changed(
        &self,
        mut callback: impl FnMut(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.button_layout_observers
            .insert(Box::new(move |window, cx| {
                callback(window, cx);
                true
            }))
    }

    /// Replaces the root entity of the window with a new one.
    pub fn replace_root<E>(
        &mut self,
        cx: &mut App,
        build_view: impl FnOnce(&mut Window, &mut Context<E>) -> E,
    ) -> Entity<E>
    where
        E: 'static + Render,
    {
        let view = cx.new(|cx| build_view(self, cx));
        self.root = Some(view.clone().into());
        self.refresh();
        view
    }

    /// Returns the root entity of the window, if it has one.
    pub fn root<E>(&self) -> Option<Option<Entity<E>>>
    where
        E: 'static + Render,
    {
        self.root
            .as_ref()
            .map(|view| view.clone().downcast::<E>().ok())
    }

    /// Obtain a handle to the window that belongs to this context.
    pub fn window_handle(&self) -> AnyWindowHandle {
        self.handle
    }

    /// Wakes this window from a producer thread when a surface frame is ready.
    pub fn surface_frame_waker(&self) -> Option<crate::SurfaceFrameWaker> {
        self.surface_frame_waker.clone()
    }

    /// Mark the window as dirty, scheduling it to be redrawn on the next frame.
    pub fn refresh(&mut self) {
        if self.invalidator.not_drawing() {
            self.refreshing = true;
            self.invalidator.set_dirty(true);
        }
    }

    /// Close this window.
    pub fn remove_window(&mut self) {
        self.removed = true;
    }

    /// Obtain the currently focused [`FocusHandle`]. If no elements are focused, returns `None`.
    pub fn focused(&self, cx: &App) -> Option<FocusHandle> {
        self.focus
            .and_then(|id| FocusHandle::for_id(id, &cx.focus_handles))
    }

    /// While focus-lost listeners are being dispatched, returns the closest ancestor of the
    /// previously focused element that can still receive focus, making it a suitable target
    /// for focus restoration. Returns `None` at all other times, or when no such ancestor exists.
    pub fn focus_lost_restore_target(&self, cx: &App) -> Option<FocusHandle> {
        let (_leaf, ancestors) = self.focus_lost_path.split_last()?;
        ancestors.iter().rev().find_map(|id| {
            self.rendered_frame.dispatch_tree.focusable_node_id(*id)?;
            FocusHandle::for_id(*id, &cx.focus_handles)
        })
    }

    /// Move focus to the element associated with the given [`FocusHandle`].
    pub fn focus(&mut self, handle: &FocusHandle, cx: &mut App) {
        if !self.focus_enabled || self.focus == Some(handle.id) {
            return;
        }

        self.end_composition_before_focusing_native_view(handle.id, cx);
        self.focus = Some(handle.id);
        self.sync_native_view_focus();
        self.focus_generation = self.focus_generation.wrapping_add(1);
        self.clear_pending_keystrokes(cx);

        self.refresh();
    }

    /// Remove focus from all elements within this context's window.
    pub fn blur(&mut self, cx: &mut App) {
        self.clear_pending_keystrokes(cx);

        if !self.focus_enabled {
            return;
        }

        if self.focus.is_some() {
            self.focus_generation = self.focus_generation.wrapping_add(1);
        }
        self.focus = None;
        self.sync_native_view_focus();
        self.refresh();
    }

    /// Blur the window and don't allow anything in it to be focused again.
    pub fn disable_focus(&mut self, cx: &mut App) {
        self.blur(cx);
        self.focus_enabled = false;
    }

    /// Move focus to next tab stop.
    pub fn focus_next(&mut self, cx: &mut App) {
        if !self.focus_enabled {
            return;
        }

        if let Some(handle) = self.rendered_frame.tab_stops.next(self.focus.as_ref()) {
            self.focus(&handle, cx)
        }
    }

    /// Move focus to previous tab stop.
    pub fn focus_prev(&mut self, cx: &mut App) {
        if !self.focus_enabled {
            return;
        }

        if let Some(handle) = self.rendered_frame.tab_stops.prev(self.focus.as_ref()) {
            self.focus(&handle, cx)
        }
    }

    /// Accessor for the text system.
    pub fn text_system(&self) -> &Rc<WindowTextSystem> {
        &self.text_system
    }

    /// The current text style. Which is composed of all the style refinements provided to `with_text_style`.
    pub fn text_style(&self) -> TextStyle {
        let mut style = self.vn_text_style_unresolved();
        if style.line_height == crate::line_height_normal() {
            style.line_height_was_normal = true;
            let size = style.font_size.to_pixels(self.rem_size());
            if size > Pixels::ZERO {
                let font = style.font();
                let text_system = self.text_system();
                let used = text_system.adjusted_font_size(&font, size, style.font_size_adjust);
                let normal = text_system.normal_line_height_with(&font, used, style.line_metrics);
                style.line_height = crate::relative(f32::from(normal) / f32::from(size));
            } else {
                style.line_height = crate::relative(0.0);
            }
        }
        style
    }

    /// vue-native fork: [`Self::text_style`] with `line-height: normal` left unresolved, for a
    /// caller that does not read the line height and should not look up the font.
    pub(crate) fn vn_text_style_unresolved(&self) -> TextStyle {
        let mut style = TextStyle::default();
        for refinement in &self.text_style_stack {
            style.refine(refinement);
        }
        style
    }

    /// Check if the platform window is maximized.
    ///
    /// On some platforms (namely Windows) this is different than the bounds being the size of the display
    pub fn is_maximized(&self) -> bool {
        self.platform_window.is_maximized()
    }

    /// request a certain window decoration (Wayland)
    pub fn request_decorations(&self, decorations: WindowDecorations) {
        self.platform_window.request_decorations(decorations);
    }

    /// Set the exclusive zone for a layer-shell surface: how much screen space it
    /// reserves so other surfaces avoid occluding it (e.g. a panel reserving space).
    /// Positive values reserve that distance from the anchored edge, 0 lets the
    /// surface be moved out of others' exclusive zones, and -1 ignores reserved
    /// space and may extend under other surfaces. (Wayland layer-shell windows only)
    pub fn set_exclusive_zone(&self, zone: Pixels) {
        self.platform_window.set_exclusive_zone(zone);
    }

    /// Set which anchored edge a layer-shell surface's exclusive zone applies to.
    /// This is only needed to disambiguate a corner-anchored surface; otherwise the
    /// edge is deduced from the anchor. The edge must be a single edge the surface
    /// is anchored to, or it is ignored. (Wayland layer-shell windows only)
    #[cfg(all(target_os = "linux", feature = "wayland"))]
    pub fn set_exclusive_edge(&self, edge: crate::layer_shell::Anchor) {
        self.platform_window.set_exclusive_edge(edge);
    }

    /// Start an interactive window resize operation if this window is resizable.
    pub fn start_window_resize(&self, edge: ResizeEdge) {
        if self.is_resizable {
            self.platform_window.start_window_resize(edge);
        }
    }

    /// Linux (wayland) only: Set the window's input region, the area that receives pointer
    /// and touch input. Events outside it pass through to whatever is below the window.
    ///
    /// - `Some(rects)` restricts input to the union of `rects`, in window coordinates.
    /// - `Some(&[])` is an empty region, so the window receives no pointer or touch input.
    /// - `None` resets the region to the default, so the whole window receives input again.
    pub fn set_input_region(&self, region: Option<&[Bounds<Pixels>]>) {
        self.platform_window.set_input_region(region);
    }

    /// Return the `WindowBounds` to indicate that how a window should be opened
    /// after it has been closed
    pub fn window_bounds(&self) -> WindowBounds {
        self.platform_window.window_bounds()
    }

    pub(crate) fn last_window_bounds(&self) -> WindowBounds {
        self.last_window_bounds
    }

    pub(crate) fn display_id(&self) -> Option<DisplayId> {
        self.display_id
    }

    /// Return the `WindowBounds` excluding insets (Wayland and X11)
    pub fn inner_window_bounds(&self) -> WindowBounds {
        self.platform_window.inner_window_bounds()
    }

    /// vue-native: Windows' composition device and the container visual drawn
    /// UNDER this window's surface (see `PlatformWindow::vn_composition_underlay`):
    /// owned COM pointers, released by the caller.
    pub fn vn_composition_underlay(&self) -> Option<(usize, usize)> {
        self.platform_window.vn_composition_underlay()
    }

    /// vue-native: commits the composition device right after this window's
    /// next successful present (`after_present`), or now. A host that changes
    /// visuals under the window during paint commits them with the frame.
    pub fn vn_composition_commit(&self, after_present: bool) {
        self.platform_window.vn_composition_commit(after_present);
    }

    /// vue-native: called after each commit made for [`Self::vn_composition_commit`].
    pub fn vn_on_composition_commit(&self, callback: Box<dyn FnMut()>) {
        self.platform_window.vn_on_composition_commit(callback);
    }

    /// vue-native: calls `callback` on this thread right after each page frame
    /// is handed to the platform (drawn and presented or committed), with its
    /// sequence number in this window, counting from 1. Replaces any earlier one.
    pub fn vn_on_frame_submitted(&mut self, mut callback: Box<dyn FnMut(u64)>) {
        self.vn_on_frame_submission(Box::new(move |frame| callback(frame.sequence)));
    }

    /// Calls `callback` on the UI thread with the layer pictures and display target of each submit.
    pub fn vn_on_frame_submission(&mut self, callback: Box<dyn FnMut(VnSubmittedFrame<'_>)>) {
        self.vn_on_frame_submitted = Some(callback);
    }

    /// vue-native: the page frames handed to the platform so far.
    pub fn vn_frames_submitted(&self) -> u64 {
        self.vn_frames_submitted
    }

    /// Signals when Metal has rendered the next drawable of this size and scheduled it with Core Animation.
    #[cfg(target_os = "macos")]
    pub fn vn_next_drawable_ready(&self, size: Size<DevicePixels>) -> Arc<AtomicBool> {
        self.platform_window.vn_next_drawable_ready(size)
    }

    /// vue-native: the keys of the underlays ([`Self::vn_paint_underlay`]) a
    /// backdrop sampled in the frame last drawn.
    pub fn vn_underlays_read(&self) -> Vec<u64> {
        self.rendered_frame.scene.vn_underlays_read().collect()
    }

    /// vue-native: records a picture under the page at `place` (device
    /// pixels), which backdrop snapshots composite under the page's pixels; see
    /// [`crate::VnUnderlay`]. `picture` is drawn into `content` with the
    /// current image headroom ([`Self::with_signed_image_headroom`]); without
    /// one the source is only tracked for reads.
    pub fn vn_paint_underlay(
        &mut self,
        key: u64,
        place: crate::VnUnderlayPlace,
        picture: Option<Arc<RenderImage>>,
    ) -> Result<()> {
        self.vn_paint_underlay_frame(key, place, picture, None)
    }

    /// Like [`Self::vn_paint_underlay`], with the frame ID of the live atlas tile.
    /// Update the cell when replacing the tile's pixels in place. Give a new tile a new cell.
    pub fn vn_paint_underlay_frame(
        &mut self,
        key: u64,
        place: crate::VnUnderlayPlace,
        picture: Option<Arc<RenderImage>>,
        frame: Option<Rc<Cell<u64>>>,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();
        let tile = match &picture {
            Some(data) => self.sprite_atlas.get_or_insert_with(
                RenderImageParams {
                    image_id: data.id,
                    frame_index: 0,
                }
                .into(),
                &mut || {
                    Ok(data
                        .as_bytes(0)
                        .map(|bytes| (data.size(0), Cow::Borrowed(bytes))))
                },
            )?,
            None => None,
        };
        let (headroom, signed) = self.element_image_headroom;
        let headroom = tile
            .filter(|tile| tile.texture_id.kind == AtlasTextureKind::PolychromeHdr)
            .map(|_| headroom);
        let px = |b: [f32; 4]| Bounds {
            origin: point(ScaledPixels(b[0]), ScaledPixels(b[1])),
            size: size(ScaledPixels(b[2].max(0.)), ScaledPixels(b[3].max(0.))),
        };
        let [top_left, top_right, bottom_right, bottom_left] = place.radii.map(ScaledPixels);
        let underlay = crate::VnUnderlay {
            order: 0,
            sampling: PolychromeSprite::sampling_word(headroom, 0, signed),
            tile: tile.unwrap_or(AtlasTile {
                texture_id: crate::AtlasTextureId {
                    index: 0,
                    kind: AtlasTextureKind::Polychrome,
                },
                tile_id: crate::TileId(0),
                padding: 0,
                bounds: Bounds::default(),
            }),
            bounds: px(place.bounds),
            clip: px(place.clip),
            corner_radii: Corners {
                top_left,
                top_right,
                bottom_right,
                bottom_left,
            },
            content: px(place.content),
            opacity: place.opacity,
            flags: if tile.is_some() {
                crate::vn_underlay_flags::PICTURE
            } else {
                0
            },
            key: [key as u32, (key >> 32) as u32],
            pad: [0; 2],
        };
        self.next_frame
            .scene
            .vn_insert_underlay_frame(underlay, frame);
        Ok(())
    }

    /// vue-native: maximizes or leaves the maximized state without toggling.
    pub fn vn_set_maximized(&self, maximized: bool) {
        self.platform_window.vn_set_maximized(maximized)
    }

    /// vue-native: the platform's own maximized (zoomed) state.
    pub fn vn_is_zoomed(&self) -> bool {
        self.platform_window.vn_is_zoomed()
    }

    /// vue-native: minimized, where the platform reports it.
    pub fn vn_is_minimized(&self) -> bool {
        self.platform_window.vn_is_minimized()
    }

    /// vue-native: leaves the minimized state.
    pub fn vn_unminimize(&self) {
        self.platform_window.vn_unminimize()
    }

    /// vue-native: hides the window without minimizing it; false where unsupported.
    pub fn vn_hide(&self) -> bool {
        self.platform_window.vn_hide()
    }

    /// vue-native: false while hidden by [`Self::vn_hide`] or not yet shown.
    pub fn vn_is_shown(&self) -> bool {
        self.platform_window.vn_is_shown()
    }

    /// vue-native: moves and/or resizes the outer frame, in the space of [`Self::bounds`];
    /// false when the platform refuses part of it.
    pub fn vn_set_frame(&self, origin: Option<Point<Pixels>>, size: Option<Size<Pixels>>) -> bool {
        self.platform_window.vn_set_frame(origin, size)
    }

    /// Actual lower-left origin of the AppKit close button in its title-bar container.
    pub fn vn_traffic_light_position(&self) -> Option<Point<Pixels>> {
        self.platform_window.vn_traffic_light_position()
    }

    /// Restore the platform's standard caption button positions.
    pub fn vn_restore_traffic_light_position(&self) {
        self.platform_window.vn_restore_traffic_light_position();
    }

    /// Set the live content-size constraints.
    pub fn vn_set_size_constraints(&self, constraints: crate::WindowSizeConstraints) {
        self.platform_window.vn_set_size_constraints(constraints);
    }

    /// Whether the selected pointing device can currently receive feedback.
    pub fn vn_haptics_supported(&self, target: crate::HapticTarget) -> bool {
        self.platform_window.vn_haptics_supported(target)
    }

    /// Patterns this device implements directly, without playing feedback.
    pub fn vn_haptic_patterns(&self, target: crate::HapticTarget) -> Vec<crate::HapticPattern> {
        self.platform_window.vn_haptic_patterns(target)
    }

    /// Submit the first available exact pattern to this device.
    /// On fixed-strength hardware the device supplies its usual intensity.
    pub fn vn_haptic_at_strength(
        &self,
        patterns: &[crate::HapticPattern],
        target: crate::HapticTarget,
        strength: f32,
    ) -> bool {
        self.platform_window
            .vn_haptic_at_strength(patterns, target, strength)
    }

    /// Capture this device's discrete pulse for the lifetime of a timed sequence.
    pub fn vn_prepare_haptic_pulse(
        &self,
        target: crate::HapticTarget,
    ) -> Option<Box<dyn Fn(f32) -> bool>> {
        self.platform_window.vn_prepare_haptic_pulse(target)
    }

    /// Submit the first available exact pattern to this device.
    pub fn vn_perform_first_haptic(
        &mut self,
        patterns: &[crate::HapticPattern],
        target: crate::HapticTarget,
        after_present: bool,
    ) -> bool {
        let accepted =
            self.platform_window
                .vn_perform_first_haptic(patterns, target, after_present);
        self.finish_haptic_request(accepted, after_present)
    }

    /// Submit an effect, optionally synchronized with the next window frame.
    pub fn vn_perform_haptic(
        &mut self,
        pattern: crate::HapticPattern,
        target: crate::HapticTarget,
        after_present: bool,
    ) -> bool {
        let accepted = self
            .platform_window
            .vn_perform_haptic(pattern, target, after_present);
        self.finish_haptic_request(accepted, after_present)
    }

    fn finish_haptic_request(&mut self, accepted: bool, after_present: bool) -> bool {
        if accepted && after_present {
            self.refresh();
        }
        accepted
    }

    /// Stop a running or queued effect for this pointer.
    pub fn vn_stop_haptic(&self, target: crate::HapticTarget) -> bool {
        self.platform_window.vn_stop_haptic(target)
    }

    /// Change the opacity of the native window, where supported by the compositor.
    pub fn vn_set_opacity(&self, opacity: f32) -> bool {
        self.platform_window.vn_set_opacity(opacity)
    }

    /// Request visibility on every workspace, including fullscreen Spaces on macOS.
    pub fn vn_set_all_workspaces(&self, on: bool) -> bool {
        self.platform_window.vn_set_all_workspaces(on)
    }

    /// Show or hide the standard title-bar buttons where the platform supports it.
    pub fn vn_set_window_buttons(&self, visible: bool, opacity: f32) {
        self.platform_window.vn_set_window_buttons(visible, opacity);
    }

    /// Bounds of visible native title-bar buttons relative to the content viewport.
    pub fn vn_window_buttons_rect(&self) -> Option<Bounds<Pixels>> {
        self.platform_window.vn_window_buttons_rect()
    }

    /// Platform-specific native window state for devtools.
    pub fn platform_debug_state(&self) -> serde_json::Value {
        self.platform_window.debug_state()
    }

    /// Mask the content during AppKit's fullscreen animation and reveal it on completion.
    pub fn vn_toggle_fullscreen_faded(&self) {
        self.platform_window.vn_toggle_fullscreen_faded();
    }

    /// Observe the start, completion or cancellation of a native fullscreen animation.
    pub fn vn_on_fullscreen_transition(
        &self,
        callback: impl Fn(crate::WindowFullscreenTransition) + 'static,
    ) {
        self.platform_window
            .vn_on_fullscreen_transition(Box::new(callback));
    }

    /// vue-native: keeps the window above normal windows; false where unsupported.
    pub fn vn_set_always_on_top(&self, on: bool) -> bool {
        self.platform_window.vn_set_always_on_top(on)
    }

    /// vue-native: whether the platform's own maximize control is enabled.
    pub fn vn_set_maximizable(&self, maximizable: bool) {
        self.platform_window.vn_set_maximizable(maximizable)
    }

    /// vue-native: lets pointer input pass through; false where unsupported.
    pub fn vn_set_ignore_mouse(&self, ignore: bool) -> bool {
        self.platform_window.vn_set_ignore_mouse(ignore)
    }

    /// vue-native: keeps the contents out of screen capture; false where unsupported.
    pub fn vn_set_content_protection(&self, on: bool) -> bool {
        self.platform_window.vn_set_content_protection(on)
    }

    /// vue-native: closes as the platform's close button would; the should-close callback decides.
    pub fn vn_request_close(&self) {
        self.platform_window.vn_request_close()
    }

    /// Encode the window's native restorable state into an opaque blob.
    /// Returns `None` on platforms without native state restoration or if encoding fails.
    pub fn native_window_state(&self) -> Option<Vec<u8>> {
        self.platform_window.native_window_state()
    }

    /// Restore the window's native state from a blob previously produced
    /// by [`Window::native_window_state`]. A no-op on platforms without native state restoration.
    pub fn restore_native_window_state(&self, state: &[u8]) {
        self.platform_window.restore_native_window_state(state);
    }

    /// Dispatch the given action on the currently focused element.
    pub fn dispatch_action(&mut self, action: Box<dyn Action>, cx: &mut App) {
        let focus_id = self.focused(cx).map(|handle| handle.id);

        let window = self.handle;
        cx.defer(move |cx| {
            window
                .update(cx, |_, window, cx| {
                    let node_id = window.focus_node_id_in_rendered_frame(focus_id);
                    window.dispatch_action_on_node(node_id, action.as_ref(), cx);
                })
                .with_context(|| format!("dispatching action for window {:?}", window.window_id()))
                .log_err();
        })
    }

    pub(crate) fn dispatch_keystroke_observers(
        &mut self,
        keystroke: &Keystroke,
        input_preference: InputPreference,
        action: Option<&dyn Action>,
        context_stack: Vec<KeyContext>,
        cx: &mut App,
    ) {
        cx.keystroke_observers.clone().retain(move |callback| {
            (callback)(
                &KeystrokeEvent {
                    key_down: None,
                    keystroke: keystroke.clone(),
                    input_preference,
                    action: action.map(|action| action.boxed_clone()),
                    context_stack: context_stack.clone(),
                },
                self,
                cx,
            )
        });
    }

    pub(crate) fn dispatch_keystroke_interceptors(
        &mut self,
        keystroke: &Keystroke,
        key_down: Option<&KeyDownEvent>,
        input_preference: InputPreference,
        context_stack: Vec<KeyContext>,
        cx: &mut App,
    ) {
        cx.keystroke_interceptors.clone().retain(move |callback| {
            (callback)(
                &KeystrokeEvent {
                    key_down: key_down.cloned(),
                    keystroke: keystroke.clone(),
                    input_preference,
                    action: None,
                    context_stack: context_stack.clone(),
                },
                self,
                cx,
            )
        });
    }

    /// Schedules the given function to be run at the end of the current effect cycle, allowing entities
    /// that are currently on the stack to be returned to the app.
    pub fn defer(&self, cx: &mut App, f: impl FnOnce(&mut Window, &mut App) + 'static) {
        let handle = self.handle;
        cx.defer(move |cx| {
            handle.update(cx, |_, window, cx| f(window, cx)).ok();
        });
    }

    /// Subscribe to events emitted by a entity.
    /// The entity to which you're subscribing must implement the [`EventEmitter`] trait.
    /// The callback will be invoked a handle to the emitting entity, the event, and a window context for the current window.
    pub fn observe<T: 'static>(
        &mut self,
        observed: &Entity<T>,
        cx: &mut App,
        mut on_notify: impl FnMut(Entity<T>, &mut Window, &mut App) + 'static,
    ) -> Subscription {
        let entity_id = observed.entity_id();
        let observed = observed.downgrade();
        let window_handle = self.handle;
        cx.new_observer(
            entity_id,
            Box::new(move |cx| {
                window_handle
                    .update(cx, |_, window, cx| {
                        if let Some(handle) = observed.upgrade() {
                            on_notify(handle, window, cx);
                            true
                        } else {
                            false
                        }
                    })
                    .unwrap_or(false)
            }),
        )
    }

    /// Subscribe to events emitted by a entity.
    /// The entity to which you're subscribing must implement the [`EventEmitter`] trait.
    /// The callback will be invoked a handle to the emitting entity, the event, and a window context for the current window.
    pub fn subscribe<Emitter, Evt>(
        &mut self,
        entity: &Entity<Emitter>,
        cx: &mut App,
        mut on_event: impl FnMut(Entity<Emitter>, &Evt, &mut Window, &mut App) + 'static,
    ) -> Subscription
    where
        Emitter: EventEmitter<Evt>,
        Evt: 'static,
    {
        let entity_id = entity.entity_id();
        let handle = entity.downgrade();
        let window_handle = self.handle;
        cx.new_subscription(
            entity_id,
            (
                TypeId::of::<Evt>(),
                Box::new(move |event, cx| {
                    window_handle
                        .update(cx, |_, window, cx| {
                            if let Some(entity) = handle.upgrade() {
                                let event = event.downcast_ref().expect("invalid event type");
                                on_event(entity, event, window, cx);
                                true
                            } else {
                                false
                            }
                        })
                        .unwrap_or(false)
                }),
            ),
        )
    }

    /// Register a callback to be invoked when the given `Entity` is released.
    pub fn observe_release<T>(
        &self,
        entity: &Entity<T>,
        cx: &mut App,
        on_release: impl FnOnce(&mut T, &mut Window, &mut App) + 'static,
    ) -> Subscription
    where
        T: 'static,
    {
        let entity_id = entity.entity_id();
        let window_handle = self.handle;
        cx.release_listeners.insert(
            entity_id,
            Box::new(move |entity, cx| {
                let entity = entity.downcast_mut().expect("invalid entity type");
                let _ = window_handle.update(cx, |_, window, cx| on_release(entity, window, cx));
            }),
        )
    }

    /// Creates an [`AsyncWindowContext`], which has a static lifetime and can be held across
    /// await points in async code.
    pub fn to_async(&self, cx: &App) -> AsyncWindowContext {
        AsyncWindowContext::new_context(cx.to_async(), self.handle)
    }

    /// Schedule the given closure to be run directly after the current frame is rendered.
    pub fn on_next_frame(&self, callback: impl FnOnce(&mut Window, &mut App) + 'static) {
        RefCell::borrow_mut(&self.next_frame_callbacks).push(Box::new(callback));
        self.next_frame_wanted.set(true);
        self.platform_window.schedule_frame();
        // Next-frame callbacks create frame demand without dirtying the
        // window, so the platform's frame source must be woken explicitly.
        self.invalidator.wake_platform();
    }

    /// vue-native fork: like [`Self::on_next_frame`], but rides along with the
    /// next frame the platform delivers without asking for one. A frame source
    /// that paces idle windows can then let a self-rescheduling pump wait for
    /// real demand (input, an invalidation, an `on_next_frame`) or its own
    /// deadline; one that delivers every refresh runs it on the next.
    pub fn on_next_frame_passive(&self, callback: impl FnOnce(&mut Window, &mut App) + 'static) {
        RefCell::borrow_mut(&self.next_frame_callbacks).push(Box::new(callback));
    }

    /// Schedule a frame to be drawn on the next animation frame.
    ///
    /// This is useful for elements that need to animate continuously, such as a video player or an animated GIF.
    /// It will cause the window to redraw on the next frame, even if no other changes have occurred.
    ///
    /// If called from within a view, it will notify that view on the next frame. Otherwise, it will refresh the entire window.
    ///
    /// Callers driving purely decorative animations (spinners, pulses, and the
    /// like) should prefer [`AnimationExt::with_animation`](crate::AnimationExt::with_animation),
    /// which automatically respects [`App::reduce_motion`]. When using this
    /// method directly for decorative motion, check [`App::reduce_motion`]
    /// and skip the frame request when it is set.
    pub fn request_animation_frame(&self) {
        let entity = self.current_view();
        self.on_next_frame(move |_, cx| cx.notify(entity));
    }

    pub(crate) fn advance_scene_animations(&mut self, cx: &App) {
        let elapsed = cx.background_executor().now() - cx.synced_animation_epoch;
        self.rendered_frame.scene.advance_animations(elapsed);
    }

    /// Runs all callbacks scheduled via [`Self::on_next_frame`], returning how many ran.
    ///
    /// Tests have no platform frame loop, so this simulates the delivery of the
    /// next frame.
    #[cfg(any(test, feature = "test-support"))]
    pub fn simulate_next_frame(&mut self, cx: &mut App) -> usize {
        let callbacks = self.next_frame_callbacks.take();
        self.next_frame_wanted.set(false);
        let count = callbacks.len();
        for callback in callbacks {
            callback(self, cx);
        }
        count
    }

    /// Spawn the future returned by the given closure on the application thread pool.
    /// The closure is provided a handle to the current window and an `AsyncWindowContext` for
    /// use within your future.
    #[track_caller]
    pub fn spawn<AsyncFn, R>(&self, cx: &App, f: AsyncFn) -> Task<R>
    where
        R: 'static,
        AsyncFn: AsyncFnOnce(&mut AsyncWindowContext) -> R + 'static,
    {
        let handle = self.handle;
        cx.spawn(async move |app| {
            let mut async_window_cx = AsyncWindowContext::new_context(app.clone(), handle);
            f(&mut async_window_cx).await
        })
    }

    /// Spawn the future returned by the given closure on the application thread
    /// pool, with the given priority. The closure is provided a handle to the
    /// current window and an `AsyncWindowContext` for use within your future.
    #[track_caller]
    pub fn spawn_with_priority<AsyncFn, R>(
        &self,
        priority: Priority,
        cx: &App,
        f: AsyncFn,
    ) -> Task<R>
    where
        R: 'static,
        AsyncFn: AsyncFnOnce(&mut AsyncWindowContext) -> R + 'static,
    {
        let handle = self.handle;
        cx.spawn_with_priority(priority, async move |app| {
            let mut async_window_cx = AsyncWindowContext::new_context(app.clone(), handle);
            f(&mut async_window_cx).await
        })
    }

    /// Notify the window that its bounds have changed.
    ///
    /// This updates internal state like `viewport_size` and `scale_factor` from
    /// the platform window, then notifies observers. Normally called automatically
    /// by the platform's resize callback, but exposed publicly for test infrastructure.
    pub fn bounds_changed(&mut self, cx: &mut App) {
        let scale_factor = self.platform_window.scale_factor();
        if self.scale_factor != scale_factor {
            self.scale_factor = scale_factor;
            if let Some(layout_engine) = self.layout_engine.as_mut() {
                layout_engine.clear_layout_cache();
            }
        }
        self.viewport_size = self.platform_window.content_size();
        self.last_window_bounds = self.platform_window.window_bounds();
        cx.sync_window_update_entry(self);
        self.mouse_position = self.platform_window.mouse_position();

        self.refresh();

        self.bounds_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    fn display_changed(handle: AnyWindowHandle, cx: &mut App) {
        let moved_to = handle
            .update(cx, |_, window, _| {
                let display_id = window.platform_window.display().map(|display| display.id());
                let moved = display_id != window.display_id;
                window.display_id = display_id;
                moved.then_some(display_id)
            })
            .with_context(|| {
                format!(
                    "handling display change for window {:?}",
                    handle.window_id()
                )
            })
            .log_err()
            .flatten();
        let Some(display_id) = moved_to else {
            return;
        };
        // The platform's notifications about the window and about displays
        // arrive in no guaranteed order, so make sure App knows the display
        // before the window's observers read its state.
        if let Some(display_id) = display_id
            && !cx.knows_display(display_id)
        {
            cx.displays_changed();
        }
        handle
            .update(cx, |_, window, cx| window.notify_display_observers(cx))
            .with_context(|| {
                format!(
                    "notifying display observers for window {:?}",
                    handle.window_id()
                )
            })
            .log_err();
    }

    pub(crate) fn notify_display_observers(&mut self, cx: &mut App) {
        self.display_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    /// The time between refreshes of the display the window is on, as of the
    /// platform's last display change notification. Variable refresh rate
    /// displays report their maximum rate. Returns `None` when the platform
    /// doesn't report it.
    pub fn refresh_interval(&self, cx: &App) -> Option<Duration> {
        cx.display_refresh_interval(self.display_id?)
    }

    /// Registers a callback invoked when the window moves to another display
    /// or its display's properties change, for example its refresh
    /// interval. [`Self::refresh_interval`] already returns the new value
    /// when the callback runs.
    pub fn observe_window_display(
        &self,
        mut callback: impl FnMut(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        self.display_observers.insert(Box::new(move |window, cx| {
            callback(window, cx);
            true
        }))
    }

    /// Returns the bounds of the current window in the global coordinate space, which could span across multiple displays.
    pub fn bounds(&self) -> Bounds<Pixels> {
        self.platform_window.bounds()
    }

    /// The compositor-configured popup geometry in its parent's surface coordinates, when available.
    pub fn popup_bounds_in_parent(&self) -> Option<Bounds<Pixels>> {
        self.platform_window.popup_bounds_in_parent()
    }

    /// Requests a new size from the popup's positioner. If it cannot reposition the popup,
    /// the caller can reopen it with the new size.
    pub fn try_resize_popup(&mut self, size: Size<Pixels>) -> bool {
        self.platform_window.try_resize_popup(size)
    }

    /// Returns the regions of this window obscured by system UI and the keyboard.
    pub fn insets(&self) -> WindowInsets {
        self.platform_window.insets()
    }

    /// Renders the current frame's scene to a texture and returns the pixel data as an RGBA image.
    /// This does not present the frame to screen - useful for visual testing where we want
    /// to capture what would be rendered without displaying it or requiring the window to be visible.
    //
    // vue-native: upstream gates this on `test`/`test-support`. Our devtools
    // screenshot command is a first-class *product* feature that an agent
    // drives against a normal (non-test) build, and a headless readback of the
    // render target is strictly better than `PrintWindow` for it — it is the
    // client area exactly, needs no invisible-border correction, and does not
    // depend on DWM holding a live composition. So the gate is dropped rather
    // than widened to another feature flag: a feature would have to be plumbed
    // through `gpui`, `gpui_windows`, `gpui_macos` and `gpui_apple`, which is
    // four more merge surfaces than deleting four attributes.
    pub fn render_to_image(&self) -> anyhow::Result<image::RgbaImage> {
        self.platform_window
            .render_to_image(&self.rendered_frame.scene)
    }

    /// Effects actually submitted in the last frame, including isolated content layers.
    pub fn vn_painted_effects(&self) -> impl Iterator<Item = &EffectQuad> {
        let scene = &self.rendered_frame.scene;
        scene
            .effect_quads
            .iter()
            .chain(scene.vn_effect_draws.iter().map(|d| &d.quad))
    }

    /// Whether this window currently needs automatic power and pressure updates.
    pub fn vn_uses_auto_effect_quality(&self) -> bool {
        self.vn_painted_effects()
            .any(|q| q.flags & crate::EFFECT_FLAG_AUTO_QUALITY != 0)
    }

    fn schedule_effect_wakeup(&mut self, cx: &App) {
        let Some(deadline) = self.vn_effect_ticks.values().min().copied() else {
            return;
        };
        if self
            .vn_effect_wakeup
            .as_ref()
            .is_some_and(|(armed, _)| *armed <= deadline)
        {
            return;
        }
        self.vn_effect_wakeup = Some((
            deadline,
            self.spawn(cx, async move |cx| {
                cx.background_executor
                    .timer(deadline.saturating_duration_since(Instant::now()))
                    .await;
                let _ = cx.update(|window, cx| {
                    window.vn_effect_wakeup.take();
                    let now = Instant::now();
                    window.vn_effect_ticks.retain(|view, due| {
                        if *due <= now {
                            cx.notify(*view);
                            false
                        } else {
                            true
                        }
                    });
                    window.schedule_effect_wakeup(cx);
                });
            }),
        ));
    }

    /// Borrows the most recently rendered frame's scene, so benchmarks can validate their
    /// output and report batch counts without cloning it.
    #[cfg(feature = "bench-support")]
    pub fn rendered_scene(&self) -> &Scene {
        &self.rendered_frame.scene
    }

    /// Returns the quads in the most recently rendered frame's scene, so tests can assert on
    /// painted output without rasterizing the frame. Quad bounds are in scaled pixels and are
    /// not clipped; each quad carries the content mask it will be clipped to when drawn. Quads
    /// whose bounds don't intersect their content mask are culled at paint time and won't appear.
    #[cfg(any(test, feature = "test-support"))]
    pub fn painted_quads(&self) -> Vec<Quad> {
        self.rendered_frame.scene.quads.clone()
    }

    /// Returns the underlines in the most recently rendered frame's scene.
    #[cfg(any(test, feature = "test-support"))]
    pub fn painted_underlines(&self) -> Vec<Underline> {
        self.rendered_frame.scene.underlines.clone()
    }

    /// Set the content size of the window.
    pub fn resize(&mut self, size: Size<Pixels>) {
        self.platform_window.resize(size);
    }

    /// Returns whether or not the window is currently fullscreen
    pub fn is_fullscreen(&self) -> bool {
        self.platform_window.is_fullscreen()
    }

    /// Returns whether the window is currently in simple (borderless) fullscreen,
    /// where it covers the entire screen including the menu bar and notch area.
    /// Always `false` on platforms other than macOS.
    pub fn is_simple_fullscreen(&self) -> bool {
        self.platform_window.is_simple_fullscreen()
    }

    pub(crate) fn appearance_changed(&mut self, cx: &mut App) {
        self.appearance = self.platform_window.appearance();

        self.appearance_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    pub(crate) fn button_layout_changed(&mut self, cx: &mut App) {
        self.button_layout_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    /// Returns the appearance of the current window.
    pub fn appearance(&self) -> WindowAppearance {
        self.appearance
    }

    /// Returns the size of the drawable area within the window.
    pub fn viewport_size(&self) -> Size<Pixels> {
        self.viewport_size
    }

    /// Returns the platform's visible viewport in window-local logical pixels.
    ///
    /// Unlike `viewport_size`, this can shrink or move when the keyboard opens.
    /// During drawing this is a consistent frame snapshot. Outside drawing it
    /// reflects the latest platform sample, not a synchronous geometry query.
    pub fn visual_viewport_bounds(&self) -> Bounds<Pixels> {
        self.platform_window.visual_viewport_bounds()
    }

    /// Returns a conservative rectangle avoiding platform-known obscured content.
    ///
    /// Intersects the visual viewport with the full layout area inset by system
    /// safe areas and keyboard occlusion. Unknown overlays cannot be excluded.
    pub fn fully_visible_bounds(&self) -> Bounds<Pixels> {
        let insets = self.platform_window.insets().effective();
        let viewport = self.viewport_size();
        let left = insets.left.max(Pixels::ZERO).min(viewport.width);
        let top = insets.top.max(Pixels::ZERO).min(viewport.height);
        let right = (viewport.width - insets.right.max(Pixels::ZERO)).max(left);
        let bottom = (viewport.height - insets.bottom.max(Pixels::ZERO)).max(top);
        let safe_bounds = Bounds::from_corners(point(left, top), point(right, bottom));
        let mut visible = safe_bounds.intersect(&self.visual_viewport_bounds());
        visible.size.width = visible.size.width.max(Pixels::ZERO);
        visible.size.height = visible.size.height.max(Pixels::ZERO);
        visible
    }

    /// Requests the virtual keyboard for the currently focused text input.
    ///
    /// Call from a user gesture on platforms that require one. The platform may
    /// decline the request; this does not change focus or the layout viewport.
    pub fn request_virtual_keyboard(&self) {
        self.platform_window.show_soft_keyboard();
    }

    /// Requests dismissal of the virtual keyboard without changing GPUI focus.
    pub fn dismiss_virtual_keyboard(&self) {
        self.platform_window.hide_soft_keyboard();
    }

    /// Returns whether this window is focused by the operating system (receiving key events).
    pub fn is_window_active(&self) -> bool {
        self.active.get()
    }

    /// vue-native fork: while `on`, gpui treats this window as active whatever
    /// the operating system says. That covers [`Window::is_window_active`],
    /// the focus paths a frame's focus events carry (with no OS activation
    /// they are empty, so `on_focus` never fires), and the inactive-window
    /// frame throttle. The platform's activation changes are ignored while it
    /// is set.
    ///
    /// Nothing at the OS level changes: the window is not raised, activated
    /// or given keyboard focus. vue-native's test hosts open their windows
    /// behind everything and never take the foreground, yet must run focus
    /// exactly as a window in front does. Turning it off goes back to what
    /// the platform reports.
    pub fn set_assume_active(&mut self, on: bool) {
        self.assume_active = on;
        let active = on || self.platform_window.is_active();
        if self.active.replace(active) != active {
            self.refresh();
        }
    }

    /// vue-native fork: a window covered by others keeps drawing and reads as
    /// visible (macOS stops it otherwise); minimised or hidden still stops.
    pub fn set_draws_while_occluded(&self, on: bool) {
        self.platform_window.set_draws_while_occluded(on);
    }

    /// vue-native fork: draws the window high dynamic range from its next frame, or standard
    /// with `None`. False when the renderer cannot; the window then stays standard.
    pub fn set_hdr_output(&self, output: Option<HdrOutput>) -> bool {
        self.platform_window.set_hdr_output(output)
    }

    /// vue-native fork: while the window draws HDR, the display's current headroom in units of SDR
    /// white; the renderer shows no channel brighter, whatever the scene holds. `None` bounds it
    /// by the headroom the window asked for (`HdrOutput::content_headroom`).
    pub fn vn_set_live_headroom(&self, headroom: Option<f32>) {
        self.platform_window.vn_set_live_headroom(headroom)
    }

    /// Returns whether this window is considered to be the window
    /// that currently owns the mouse cursor.
    /// macOS also allows a nonactivating panel under the pointer to set its cursor.
    pub fn is_window_hovered(&self) -> bool {
        if cfg!(any(
            target_os = "windows",
            target_os = "linux",
            target_os = "freebsd"
        )) {
            self.hovered.get()
        } else {
            // vue-native fork: a macOS nonactivating panel is hovered without being active.
            self.is_window_active() || self.platform_window.is_hovered()
        }
    }

    /// Toggle zoom on the window.
    pub fn zoom_window(&self) {
        self.platform_window.zoom();
    }

    /// Opens the native title bar context menu, useful when implementing client side decorations (Wayland and X11)
    pub fn show_window_menu(&self, position: Point<Pixels>) {
        self.platform_window.show_window_menu(position)
    }

    /// Handle window movement for Linux and macOS.
    /// Tells the compositor to take control of window movement (Wayland and X11)
    ///
    /// Events may not be received during a move operation.
    pub fn start_window_move(&self) {
        self.platform_window.start_window_move()
    }

    /// When using client side decorations, set this to the width of the invisible decorations (Wayland and X11)
    pub fn set_client_inset(&mut self, inset: Pixels) {
        self.client_inset = Some(inset);
        self.platform_window.set_client_inset(inset);
    }

    /// Sets the client-drawn corner radii so platform effects can match the window's shape.
    pub fn set_client_corner_radii(&mut self, radii: Corners<Pixels>) {
        self.platform_window.set_client_corner_radii(radii);
    }

    /// Returns the client_inset value by [`Self::set_client_inset`].
    pub fn client_inset(&self) -> Option<Pixels> {
        self.client_inset
    }

    /// Returns whether the title bar window controls need to be rendered by the application (Wayland and X11)
    pub fn window_decorations(&self) -> Decorations {
        self.platform_window.window_decorations()
    }

    /// Returns whether this window is resizable.
    pub fn is_resizable(&self) -> bool {
        self.is_resizable
    }

    /// Returns whether this window is minimizable.
    pub fn is_minimizable(&self) -> bool {
        self.is_minimizable
    }

    /// Returns the controls supported by the platform.
    pub fn window_controls(&self) -> WindowControls {
        self.platform_window.window_controls()
    }

    /// Updates the window's title at the platform level.
    pub fn set_window_title(&mut self, title: &str) {
        self.platform_window.set_title(title);
        self.a11y.set_window_title(title.to_string());
    }

    /// Sets the position of the macOS traffic light buttons.
    #[cfg(target_os = "macos")]
    pub fn set_traffic_light_position(&self, position: Point<Pixels>) {
        self.platform_window.set_traffic_light_position(position);
    }

    /// Shows or hides the native macOS titlebar, including the traffic light buttons.
    #[cfg(target_os = "macos")]
    pub fn set_native_titlebar_visibility(&self, visible: bool) {
        self.platform_window.set_native_titlebar_visibility(visible);
    }

    /// Sets the application identifier.
    pub fn set_app_id(&mut self, app_id: &str) {
        self.platform_window.set_app_id(app_id);
    }

    /// Sets the window background appearance.
    pub fn set_background_appearance(&self, background_appearance: WindowBackgroundAppearance) {
        self.platform_window
            .set_background_appearance(background_appearance);
    }

    /// Whether the window currently draws the appearance last given to
    /// [`Self::set_background_appearance`]. `false` only while the platform
    /// stands in for it — a blurred macOS window in native fullscreen whose
    /// desktop picture could not be shown behind the blur — so an app can
    /// paint a background of its own exactly then.
    pub fn is_background_appearance_drawn(&self) -> bool {
        self.platform_window.is_background_appearance_drawn()
    }

    /// Mark the window as dirty at the platform level.
    pub fn set_window_edited(&mut self, edited: bool) {
        self.platform_window.set_edited(edited);
    }

    /// Set the path of the file this window represents.
    /// On macOS, this sets the window's accessibility document property (AXDocument).
    pub fn set_document_path(&self, path: Option<&std::path::Path>) {
        self.platform_window.set_document_path(path);
    }

    /// Determine the display on which the window is visible.
    pub fn display(&self, cx: &App) -> Option<Rc<dyn PlatformDisplay>> {
        cx.platform
            .displays()
            .into_iter()
            .find(|display| Some(display.id()) == self.display_id)
    }

    /// Show the platform character palette.
    pub fn show_character_palette(&self) {
        self.platform_window.show_character_palette();
    }

    /// The scale factor of the display associated with the window. For example, it could
    /// return 2.0 for a "retina" display, indicating that each logical pixel should actually
    /// be rendered as two pixels on screen.
    pub fn scale_factor(&self) -> f32 {
        self.scale_factor
    }

    /// Overrides the display scale factor for tests.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_scale_factor(&mut self, scale_factor: f32) {
        if self.scale_factor != scale_factor {
            self.scale_factor = scale_factor;
            if let Some(layout_engine) = self.layout_engine.as_mut() {
                layout_engine.clear_layout_cache();
            }
        }
        self.refresh();
    }

    /// The size of an em for the base font of the application. Adjusting this value allows the
    /// UI to scale, just like zooming a web page.
    pub fn rem_size(&self) -> Pixels {
        self.rem_size_override_stack
            .last()
            .copied()
            .unwrap_or(self.rem_size)
    }

    /// Sets the size of an em for the base font of the application. Adjusting this value allows the
    /// UI to scale, just like zooming a web page.
    pub fn set_rem_size(&mut self, rem_size: impl Into<Pixels>) {
        self.rem_size = rem_size.into();
    }

    /// Acquire a globally unique identifier for the given ElementId.
    /// Only valid for the duration of the provided closure.
    pub fn with_global_id<R>(
        &mut self,
        element_id: ElementId,
        f: impl FnOnce(&GlobalElementId, &mut Self) -> R,
    ) -> R {
        self.with_id(element_id, |this| {
            let global_id = this.element_id_stack.global_id();

            f(&global_id, this)
        })
    }

    /// Calls the provided closure with the element ID pushed on the stack.
    #[inline]
    pub fn with_id<R>(
        &mut self,
        element_id: impl Into<ElementId>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.element_id_stack.push(element_id.into());
        let result = f(self);
        self.element_id_stack.pop();
        result
    }

    /// Executes the provided function with the specified rem size.
    ///
    /// This method must only be called as part of element drawing.
    // This function is called in a highly recursive manner in editor
    // prepainting, make sure its inlined to reduce the stack burden
    #[inline]
    pub fn with_rem_size<F, R>(&mut self, rem_size: Option<impl Into<Pixels>>, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        self.invalidator.debug_assert_paint_or_prepaint();

        if let Some(rem_size) = rem_size {
            self.rem_size_override_stack.push(rem_size.into());
            let result = f(self);
            self.rem_size_override_stack.pop();
            result
        } else {
            f(self)
        }
    }

    /// The line height associated with the current text style.
    pub fn line_height(&self) -> Pixels {
        self.text_style().line_height_in_pixels(self.rem_size())
    }

    /// Rounds a logical value to the nearest device pixel.
    #[inline]
    pub fn pixel_snap(&self, value: Pixels) -> Pixels {
        px(round_to_device_pixel(value.0, self.scale_factor()) / self.scale_factor())
    }

    /// f64 variant of [`Self::pixel_snap`].
    #[inline]
    pub fn pixel_snap_f64(&self, value: f64) -> f64 {
        let scale_factor = f64::from(self.scale_factor());
        round_half_toward_zero_f64(value * scale_factor) / scale_factor
    }

    /// Snaps a bounds' origin and size to the nearest device pixel.
    #[inline]
    pub fn pixel_snap_bounds(&self, bounds: Bounds<Pixels>) -> Bounds<Pixels> {
        bounds.map(|c| self.pixel_snap(c))
    }

    /// Snaps a point's coordinates to the nearest device pixel.
    #[inline]
    pub fn pixel_snap_point(&self, position: Point<Pixels>) -> Point<Pixels> {
        position.map(|c| self.pixel_snap(c))
    }

    /// Returns the snapped device-space bounds used to paint an underline.
    pub fn underline_bounds(
        &self,
        origin: Point<Pixels>,
        width: Pixels,
        style: &UnderlineStyle,
    ) -> Bounds<ScaledPixels> {
        let scale_factor = self.scale_factor();
        let thickness = self.snap_stroke(style.thickness);
        let height = if style.wavy {
            ScaledPixels(thickness.0 * 3.)
        } else {
            thickness
        };
        Bounds {
            origin: origin.map(|c| ScaledPixels(round_to_device_pixel(c.0, scale_factor))),
            size: size(self.snap_stroke(width), height),
        }
    }

    /// Paints an underline excluding absolute device-space horizontal spans.
    pub fn paint_underline_with_exclusions(
        &mut self,
        origin: Point<Pixels>,
        width: Pixels,
        style: &UnderlineStyle,
        exclusions: &[Range<ScaledPixels>],
    ) {
        self.invalidator.debug_assert_paint();
        let underline = self.underline(origin, width, style);
        if exclusions.is_empty() {
            self.next_frame.scene.insert_primitive(underline);
            return;
        }

        let bounds = underline.bounds.intersect(&underline.content_mask.bounds);
        if bounds.is_empty() {
            return;
        }

        let mut exclusions = exclusions
            .iter()
            .filter_map(|span| {
                let start = span.start.max(bounds.left());
                let end = span.end.min(bounds.right());
                (start < end).then_some(start..end)
            })
            .collect::<SmallVec<[_; 4]>>();
        if exclusions.is_empty() {
            self.next_frame.scene.insert_primitive(underline);
            return;
        }
        exclusions.sort_unstable_by_key(|span| span.start);

        let mut paint_span = |start, end| {
            // vue-native fork: through `intersect`, so a span that ends at a
            // rounded mask's corner keeps the curve.
            let span = ContentMask::rect(Bounds::from_corners(
                point(start, bounds.top()),
                point(end, bounds.bottom()),
            ));
            self.next_frame.scene.insert_primitive(Underline {
                content_mask: underline.content_mask.intersect(&span),
                ..underline
            });
        };
        let mut start = bounds.left();
        for exclusion in exclusions {
            if start < exclusion.start {
                paint_span(start, exclusion.start);
            }
            start = start.max(exclusion.end);
        }
        if start < bounds.right() {
            paint_span(start, bounds.right());
        }
    }

    fn underline(&self, origin: Point<Pixels>, width: Pixels, style: &UnderlineStyle) -> Underline {
        Underline {
            order: 0,
            pad: 0,
            bounds: self.underline_bounds(origin, width, style),
            content_mask: self.snapped_content_mask(),
            color: style
                .color
                .unwrap_or_default()
                .opacity(self.element_opacity()),
            thickness: self.snap_stroke(style.thickness),
            wavy: style.wavy.into(),
            // vue-native fork: an underline inside a transformed box turns
            // with it, like every other primitive pushed here.
            transformation: self.element_transform,
        }
    }

    #[inline]
    fn snap_bounds(&self, bounds: Bounds<Pixels>) -> Bounds<ScaledPixels> {
        let scale_factor = self.scale_factor();
        let left = round_to_device_pixel(bounds.left().0, scale_factor);
        let top = round_to_device_pixel(bounds.top().0, scale_factor);
        let right = round_to_device_pixel(bounds.right().0, scale_factor).max(left);
        let bottom = round_to_device_pixel(bounds.bottom().0, scale_factor).max(top);
        Bounds::from_corners(
            point(ScaledPixels(left), ScaledPixels(top)),
            point(ScaledPixels(right), ScaledPixels(bottom)),
        )
    }

    /// Rounds half-to-zero but clamps any non-zero input up to 1 dp so thin strokes do not disappear.
    #[inline]
    fn snap_stroke(&self, value: Pixels) -> ScaledPixels {
        ScaledPixels(round_stroke_to_device_pixel(value.0, self.scale_factor()))
    }

    #[inline]
    fn snap_border_widths(&self, edges: Edges<Pixels>) -> Edges<ScaledPixels> {
        edges.map(|e| self.snap_stroke(*e))
    }

    /// Floors the near edge and ceils the far edge, producing a strict superset of the raw region.
    #[inline]
    fn cover_bounds(&self, bounds: Bounds<Pixels>) -> Bounds<ScaledPixels> {
        let scale_factor = self.scale_factor();
        let left = floor_to_device_pixel(bounds.left().0, scale_factor);
        let top = floor_to_device_pixel(bounds.top().0, scale_factor);
        // Rounding outward would turn an empty region into a 1px strip at
        // fractional positions, so return a zero size instead. Negative
        // sizes become zero too, because the blurred shadow shader draws a
        // negative-size hole the same as a positive one.
        if bounds.is_empty() {
            return Bounds::new(
                point(ScaledPixels(left), ScaledPixels(top)),
                Size::default(),
            );
        }
        let right = ceil_to_device_pixel(bounds.right().0, scale_factor).max(left);
        let bottom = ceil_to_device_pixel(bounds.bottom().0, scale_factor).max(top);
        Bounds::from_corners(
            point(ScaledPixels(left), ScaledPixels(top)),
            point(ScaledPixels(right), ScaledPixels(bottom)),
        )
    }

    #[inline]
    fn snapped_content_mask(&self) -> ContentMask<ScaledPixels> {
        let mask = self.content_mask();
        ContentMask {
            bounds: self.cover_bounds(mask.bounds),
            // vue-native fork: the radii scale as they are. The curve then
            // sits on the covered bounds, which are at most one device pixel
            // out from the exact ones, as the straight edges already are.
            corner_radii: mask.corner_radii.scale(self.scale_factor()),
            corner_shapes: mask.corner_shapes.scale(self.scale_factor()),
        }
    }

    /// Call to prevent the default action of an event. Currently only used to prevent
    /// parent elements from becoming focused on mouse down.
    pub fn prevent_default(&mut self) {
        self.default_prevented = true;
    }

    /// Obtain whether default has been prevented for the event currently being dispatched.
    pub fn default_prevented(&self) -> bool {
        self.default_prevented
    }

    /// Determine whether the given action is available along the dispatch path to the currently focused element.
    pub fn is_action_available(&self, action: &dyn Action, cx: &App) -> bool {
        let node_id =
            self.focus_node_id_in_rendered_frame(self.focused(cx).map(|handle| handle.id));
        self.rendered_frame
            .dispatch_tree
            .is_action_available(action, node_id)
    }

    /// Determine whether the given action is available along the dispatch path to the given focus_handle.
    pub fn is_action_available_in(&self, action: &dyn Action, focus_handle: &FocusHandle) -> bool {
        let node_id = self.focus_node_id_in_rendered_frame(Some(focus_handle.id));
        self.rendered_frame
            .dispatch_tree
            .is_action_available(action, node_id)
    }

    /// The position of the mouse relative to the window.
    pub fn mouse_position(&self) -> Point<Pixels> {
        self.mouse_position
    }

    /// Captures the pointer for the given hitbox. While captured, all mouse move and mouse up
    /// events will be routed to listeners that check this hitbox's `is_hovered` status,
    /// regardless of actual hit testing. This enables drag operations that continue
    /// even when the pointer moves outside the element's bounds.
    ///
    /// The capture is automatically released on mouse up.
    pub fn capture_pointer(&mut self, hitbox_id: HitboxId) {
        self.captured_hitbox = Some(hitbox_id);
    }

    /// Releases any active pointer capture.
    pub fn release_pointer(&mut self) {
        self.captured_hitbox = None;
    }

    /// Returns the hitbox that has captured the pointer, if any.
    pub fn captured_hitbox(&self) -> Option<HitboxId> {
        self.captured_hitbox
    }

    /// Captures the current long press for the given entity.
    ///
    /// The capture is released when the gesture ends or is cancelled, or when
    /// a replacement touch begins. A listener must also call
    /// [`Self::prevent_default`] on the started event to claim the gesture.
    pub fn capture_long_press<T: 'static>(&mut self, entity: &Entity<T>) {
        self.long_press_capture = Some(entity.entity_id());
    }

    /// Returns whether the given entity has captured the current long press.
    pub fn has_long_press_capture<T: 'static>(&self, entity: &Entity<T>) -> bool {
        self.long_press_capture == Some(entity.entity_id())
    }

    /// The current state of the keyboard's modifiers
    pub fn modifiers(&self) -> Modifiers {
        self.modifiers
    }

    /// Returns true if the last input event was keyboard-based (key press, tab navigation, etc.)
    /// This is used for focus-visible styling to show focus indicators only for keyboard navigation.
    pub fn last_input_was_keyboard(&self) -> bool {
        self.last_input_modality == InputModality::Keyboard
    }

    /// Returns whether the last input event came from a touch screen.
    pub fn last_input_was_touch(&self) -> bool {
        self.last_input_modality == InputModality::Touch
    }

    /// The current state of the keyboard's capslock
    pub fn capslock(&self) -> Capslock {
        self.capslock
    }

    /// Produces a new frame and assigns it to `rendered_frame`. To actually show
    /// the contents of the new [`Scene`], use [`Self::present`].
    #[profiling::function]
    pub fn draw(&mut self, cx: &mut App) -> ArenaClearNeeded {
        let _profile_window = crate::native_profiling::window_scope(self.platform_window.as_ref());
        let _profile = crate::native_profiling::current_span("native", "GPUI draw");
        // Drain every draw in profiler builds so a previous frame's
        // first-invalidation timestamp can't be attributed to this one.
        #[cfg(feature = "profiler")]
        let frame_dirty = self.invalidator.take_frame_dirty();
        #[cfg(feature = "profiler")]
        self.window_profiler.begin_draw();

        // Set up the per-App arena for element allocation during this draw.
        // This ensures that multiple test Apps have isolated arenas.
        let arena_scope = ElementArenaScope::enter(&cx.element_arena);

        if self.platform_window.prepare_frame() {
            self.refresh();
        }
        self.invalidate_entities();
        cx.entities.clear_accessed();
        debug_assert!(self.rendered_entity_stack.is_empty());
        self.invalidator.set_dirty(false);
        self.requested_autoscroll = None;
        self.vn_put_light_limit(self.vn_light_base);
        self.vn_light_scoped = false;

        // Restore the previously-used input handler.
        // Place it back into a None slot (left by a previous .take()) so that
        // cached paint_range indices in reuse_paint find the handler at the
        // expected position.
        if let Some(input_handler) = self.platform_window.take_input_handler() {
            if let Some(slot) = self
                .rendered_frame
                .input_handlers
                .iter_mut()
                .rev()
                .find(|h| h.is_none())
            {
                *slot = Some(input_handler);
            } else {
                self.rendered_frame.input_handlers.push(Some(input_handler));
            }
        }
        if !cx.mode.skip_drawing() {
            self.vn_scopes_painted.clear();
            self.layout_engine
                .as_mut()
                .unwrap()
                .clear_if_scale_factor_changed(self.scale_factor);
            self.draw_roots(cx);
            self.schedule_effect_wakeup(cx);
            let now = crate::effect_clock_seconds();
            self.vn_effect_phases
                .retain(|_, phase| now - phase.at < VnEffectPhase::KEEP);
            #[cfg(feature = "profiler")]
            {
                let viewport_size = self.viewport_size;
                let scale_factor = self.scale_factor();
                self.debug_frame_overlay.paint(
                    &mut self.next_frame.scene,
                    viewport_size,
                    scale_factor,
                );
            }
        }
        let _finalize = crate::native_profiling::current_span("native", "GPUI finalize frame");
        self.dirty_views.clear();
        self.next_frame.window_active = self.active.get();

        // Register requested input handler with the platform window.
        // Use .take() instead of .pop() to preserve Vec length, so that cached
        // paint_range indices remain valid for reuse_paint on the next frame.
        // Search backwards to find the last Some entry, since reuse_paint may
        // have copied None slots from the previous frame. (Fixes #50456)
        let focused_text_input = if let Some(mut input_handler) = self
            .next_frame
            .input_handlers
            .iter_mut()
            .rev()
            .find_map(|h| h.take())
        {
            let accepts_text_input = input_handler.accepts_text_input(self, cx);
            self.platform_window.set_input_handler(input_handler);
            self.focus.filter(|_| accepts_text_input)
        } else {
            None
        };
        self.apply_text_input_configuration(cx);
        let previous = mem::replace(&mut self.focused_text_input, focused_text_input);
        if previous.is_some() != focused_text_input.is_some() {
            self.platform_window
                .text_input_state_changed(if focused_text_input.is_some() {
                    TextInputStateChange::FocusGained
                } else {
                    TextInputStateChange::FocusLost
                });
        }

        {
            let _profile =
                crate::native_profiling::current_span("native", "GPUI finish layout and text");
            self.layout_engine.as_mut().unwrap().clear();
            self.text_system().finish_frame();
        }
        {
            let _profile = crate::native_profiling::current_span("native", "GPUI finish scene");
            self.next_frame.finish(&mut self.rendered_frame);
            self.vn_settle_captures();
        }

        self.invalidator.set_phase(DrawPhase::Focus);
        let previous_focus_path = self.rendered_frame.focus_path();
        let previous_window_active = self.rendered_frame.window_active;
        mem::swap(&mut self.rendered_frame, &mut self.next_frame);
        self.scene_animation_interval
            .set(self.rendered_frame.scene.animation_frame_interval());
        {
            let _profile =
                crate::native_profiling::current_span("native", "GPUI clear previous frame");
            self.next_frame.clear();
        }
        let current_focus_path = self.rendered_frame.focus_path();
        let current_window_active = self.rendered_frame.window_active;
        let mut focus_before_listeners = self.focus;

        if previous_focus_path != current_focus_path
            || previous_window_active != current_window_active
        {
            if !previous_focus_path.is_empty() && current_focus_path.is_empty() {
                self.focus_lost_path = previous_focus_path.clone();
                self.focus_lost_listeners
                    .clone()
                    .retain(|listener| listener(self, cx));
                self.focus_lost_path = SmallVec::new();
                // The focus-lost fallback (e.g. a workspace refocusing itself) may target
                // an element that isn't part of the element tree, in which case scheduling
                // a redraw below would dispatch focus-lost again, looping forever. Only
                // track focus movement caused by the focus listeners.
                focus_before_listeners = self.focus;
            }

            let event = WindowFocusEvent {
                previous_focus_path: if previous_window_active {
                    previous_focus_path
                } else {
                    Default::default()
                },
                current_focus_path: if current_window_active {
                    current_focus_path
                } else {
                    Default::default()
                },
            };
            self.focus_listeners
                .clone()
                .retain(|listener| listener(&event, self, cx));
        }

        debug_assert!(self.rendered_entity_stack.is_empty());
        self.record_entities_accessed(cx);
        self.reset_cursor_style(cx);
        self.refreshing = false;
        self.invalidator.set_phase(DrawPhase::None);
        self.vn_text_settle.end_frame();
        self.vn_arm_text_settle(cx);
        // Focus listeners may move focus (e.g. a dock forwarding focus to its active
        // panel). `Window::focus` suppresses `refresh` while a draw is in progress, so
        // schedule another frame here to render the new focus state and dispatch the
        // resulting focus events.
        if self.focus != focus_before_listeners {
            self.refresh();
        }
        self.needs_present.set(true);

        #[cfg(feature = "profiler")]
        {
            self.window_profiler
                .set_refresh_interval(self.refresh_interval(cx));
            let draw_duration = self
                .window_profiler
                .end_draw(frame_dirty.dirty_at, frame_dirty.invalidations);
            self.debug_frame_overlay.record_frame(draw_duration);
        }

        // Exit the scope to obtain the arena-clear token this draw owes; the
        // scope's teardown itself happens in `ElementArenaScope::drop`.
        arena_scope.exit(&cx.element_arena)
    }

    fn record_entities_accessed(&mut self, cx: &mut App) {
        let entities = cx.entities.take_accessed();
        let handle = self.handle;
        cx.record_entities_accessed(
            handle,
            // Try moving window invalidator into the Window
            self.invalidator.clone(),
            &entities,
        );
        cx.entities.restore_accessed(entities);
    }

    fn invalidate_entities(&mut self) {
        let mut views = self.invalidator.take_views();
        for entity in views.drain() {
            self.mark_view_dirty(entity);
        }
        self.invalidator.replace_views(views);
    }

    #[profiling::function]
    fn present(&mut self) {
        #[cfg(feature = "profiler")]
        let _foreground_turn = profiler::journal::foreground_turn();
        #[cfg(feature = "profiler")]
        let present_start = Instant::now();
        let scene = &self.rendered_frame.scene;
        if self.vn_on_frame_submitted.is_some() {
            scene.vn_begin_underlay_frame();
        }
        self.platform_window.draw(scene);
        self.vn_frames_submitted += 1;
        if let Some(submitted) = self.vn_on_frame_submitted.as_mut() {
            submitted(VnSubmittedFrame {
                sequence: self.vn_frames_submitted,
                target_present_at: self.platform_window.take_frame_presentation_target(),
                pictures: &scene.vn_take_submitted_pictures(),
            });
        }
        #[cfg(feature = "profiler")]
        self.window_profiler.record_present(
            present_start,
            Instant::now(),
            self.active.get(),
            !self.next_frame_callbacks.borrow().is_empty()
                || self.scene_animation_interval.get().is_some(),
            self.scene_animation_interval.get().is_some(),
        );
        self.needs_present.set(false);
        profiling::finish_frame!();
    }

    /// Presents the most recently drawn frame if it hasn't been presented yet.
    #[cfg(all(test, feature = "profiler"))]
    pub fn present_if_needed(&mut self) {
        if self.needs_present.get() {
            self.present();
        }
    }

    /// Returns a snapshot of the current input-latency histograms.
    #[cfg(feature = "profiler")]
    pub fn input_latency_snapshot(&self) -> profiler::InputLatencySnapshot {
        self.window_profiler.input_latency_snapshot()
    }

    /// Returns a snapshot of the current frame-duration histograms.
    #[cfg(feature = "profiler")]
    pub fn frame_duration_snapshot(&self) -> profiler::FrameDurationSnapshot {
        self.window_profiler.frame_duration_snapshot()
    }

    /// Returns the current mode of the debug frame overlay.
    #[cfg(feature = "profiler")]
    pub fn debug_frame_overlay_mode(&self) -> DebugFrameOverlayMode {
        self.debug_frame_overlay.mode()
    }

    /// Sets the mode of the debug frame overlay and schedules a redraw.
    #[cfg(feature = "profiler")]
    pub fn set_debug_frame_overlay_mode(&mut self, mode: DebugFrameOverlayMode) {
        self.debug_frame_overlay.set_mode(mode);
        self.refresh();
    }

    /// Advances the debug frame overlay through its hidden, frame-time-only,
    /// and detailed modes.
    #[cfg(feature = "profiler")]
    pub fn cycle_debug_frame_overlay_mode(&mut self) {
        self.set_debug_frame_overlay_mode(self.debug_frame_overlay.mode().next());
    }

    /// Clears the debug frame overlay's frame-time statistics, except for the
    /// total frame count, and schedules a redraw.
    #[cfg(feature = "profiler")]
    pub fn reset_debug_frame_overlay_stats(&mut self) {
        self.debug_frame_overlay.reset_stats();
        self.refresh();
    }

    fn draw_roots(&mut self, cx: &mut App) {
        self.invalidator.set_phase(DrawPhase::Prepaint);
        self.tooltip_bounds.take();

        self.a11y.sync_active_flag();
        if self.a11y.is_active() {
            self.a11y.begin_frame();
        }

        let _inspector_width: Pixels = rems(30.0).to_pixels(self.rem_size());
        let root_size = {
            #[cfg(any(feature = "inspector", debug_assertions))]
            {
                if self.inspector.is_some() {
                    let mut size = self.viewport_size;
                    size.width = (size.width - _inspector_width).max(px(0.0));
                    size
                } else {
                    self.viewport_size
                }
            }
            #[cfg(not(any(feature = "inspector", debug_assertions)))]
            {
                self.viewport_size
            }
        };

        // Layout all root elements. Like the root element on the web, which
        // stretches to fill the viewport unless explicitly sized, window roots
        // fill the window when their size is `auto`.
        let scale_factor = self.scale_factor();
        #[cfg(feature = "profiler")]
        let request_layout_start = Instant::now();
        let mut root_element = self.root.as_ref().unwrap().clone().into_any_element();
        let root_layout_id = root_element.request_layout(self, cx);
        #[cfg(feature = "profiler")]
        let prepaint_start = Instant::now();
        self.layout_engine
            .as_mut()
            .unwrap()
            .stretch_auto_size_to_fill(root_layout_id, root_size, scale_factor);
        root_element.prepaint_as_root(Point::default(), root_size.into(), self, cx);

        #[cfg(any(feature = "inspector", debug_assertions))]
        let inspector_element = self.prepaint_inspector(_inspector_width, cx);

        let deferred_hitboxes_start = self.next_frame.hitboxes.len();
        let deferred_tagged_start = self.next_frame.vn_tagged_hitboxes.len();
        self.prepaint_deferred_draws(cx);
        let deferred_hitboxes = deferred_hitboxes_start..self.next_frame.hitboxes.len();
        self.next_frame.vn_deferred_tagged =
            deferred_tagged_start..self.next_frame.vn_tagged_hitboxes.len();

        let mut prompt_element = None;
        let mut active_drag_element = None;
        let mut tooltip_element = None;
        if let Some(prompt) = self.prompt.take() {
            let mut element = prompt.view.any_view().into_any_element();
            let prompt_layout_id = element.request_layout(self, cx);
            self.layout_engine
                .as_mut()
                .unwrap()
                .stretch_auto_size_to_fill(prompt_layout_id, root_size, scale_factor);
            element.prepaint_as_root(Point::default(), root_size.into(), self, cx);
            prompt_element = Some(element);
            self.prompt = Some(prompt);
        } else if let Some(active_drag) = cx.active_drag.take() {
            let mut element = active_drag.view.clone().into_any_element();
            let offset = self.mouse_position() - active_drag.cursor_offset;
            element.prepaint_as_root(offset, AvailableSpace::min_size(), self, cx);
            active_drag_element = Some(element);
            cx.active_drag = Some(active_drag);
        } else {
            tooltip_element = self.prepaint_tooltip(cx);
        }

        self.compute_hit_order(deferred_hitboxes);
        self.mouse_hit_test = self
            .next_frame
            .hit_test(self.mouse_position, self.scale_factor);

        // Now actually paint the elements.
        #[cfg(feature = "profiler")]
        let paint_start = Instant::now();
        self.invalidator.set_phase(DrawPhase::Paint);
        root_element.paint(self, cx);

        #[cfg(any(feature = "inspector", debug_assertions))]
        self.paint_inspector(inspector_element, cx);

        self.paint_deferred_draws(cx);

        if let Some(mut prompt_element) = prompt_element {
            prompt_element.paint(self, cx);
        } else if let Some(mut drag_element) = active_drag_element {
            drag_element.paint(self, cx);
        } else if let Some(mut tooltip_element) = tooltip_element {
            tooltip_element.paint(self, cx);
        }

        #[cfg(any(feature = "inspector", debug_assertions))]
        self.paint_inspector_hitbox(cx);

        #[cfg(feature = "profiler")]
        self.window_profiler
            .record_draw_phases(profiler::DrawPhases {
                request_layout: prepaint_start.duration_since(request_layout_start),
                prepaint: paint_start.duration_since(prepaint_start),
                paint: Instant::now().duration_since(paint_start),
            });

        let _profile =
            crate::native_profiling::current_span("native", "GPUI postpaint accessibility");
        // a11y may have been activated/deactivated halfway through the frame
        let a11y_active_start_of_frame = self.a11y.is_active();
        self.a11y.sync_active_flag();
        let a11y_active_end_of_frame = self.a11y.is_active();

        let should_send_a11y_update = a11y_active_start_of_frame && a11y_active_end_of_frame;

        if a11y_active_start_of_frame {
            // Harvest frame metadata for the debug dump while the live window
            // and frame are still in scope.
            let frame_info = crate::window::a11y::debug::FrameDebugInfo {
                viewport_size: self.viewport_size,
                scale_factor: self.scale_factor,
                tab_stop_count: self.next_frame.tab_stops.tab_stop_count(),
            };
            // clear the builder state regardless
            let tree_update = self.a11y.end_frame(frame_info);

            if should_send_a11y_update {
                log::debug!(
                    "Sending a11y tree update: {} nodes",
                    tree_update.nodes.len()
                );
                self.platform_window.a11y_tree_update(tree_update);
            }
        }
    }

    fn prepaint_tooltip(&mut self, cx: &mut App) -> Option<AnyElement> {
        // Use indexing instead of iteration to avoid borrowing self for the duration of the loop.
        for tooltip_request_index in (0..self.next_frame.tooltip_requests.len()).rev() {
            let Some(Some(tooltip_request)) = self
                .next_frame
                .tooltip_requests
                .get(tooltip_request_index)
                .cloned()
            else {
                log::error!("Unexpectedly absent TooltipRequest");
                continue;
            };
            let mut element = tooltip_request.tooltip.view.clone().into_any_element();
            let mouse_position = tooltip_request.tooltip.mouse_position;
            let tooltip_size = element.layout_as_root(AvailableSpace::min_size(), self, cx);

            let mut tooltip_bounds =
                Bounds::new(mouse_position + point(px(1.), px(1.)), tooltip_size);
            let window_bounds = Bounds {
                origin: Point::default(),
                size: self.viewport_size(),
            };

            if tooltip_bounds.right() > window_bounds.right() {
                let new_x = mouse_position.x - tooltip_bounds.size.width - px(1.);
                if new_x >= Pixels::ZERO {
                    tooltip_bounds.origin.x = new_x;
                } else {
                    tooltip_bounds.origin.x = cmp::max(
                        Pixels::ZERO,
                        tooltip_bounds.origin.x - tooltip_bounds.right() - window_bounds.right(),
                    );
                }
            }

            if tooltip_bounds.bottom() > window_bounds.bottom() {
                let new_y = mouse_position.y - tooltip_bounds.size.height - px(1.);
                if new_y >= Pixels::ZERO {
                    tooltip_bounds.origin.y = new_y;
                } else {
                    tooltip_bounds.origin.y = cmp::max(
                        Pixels::ZERO,
                        tooltip_bounds.origin.y - tooltip_bounds.bottom() - window_bounds.bottom(),
                    );
                }
            }

            // It's possible for an element to have an active tooltip while not being painted (e.g.
            // via the `visible_on_hover` method). Since mouse listeners are not active in this
            // case, instead update the tooltip's visibility here.
            let is_visible =
                (tooltip_request.tooltip.check_visible_and_update)(tooltip_bounds, self, cx);
            if !is_visible {
                continue;
            }

            self.with_absolute_element_offset(tooltip_bounds.origin, |window| {
                element.prepaint(window, cx)
            });

            self.tooltip_bounds = Some(TooltipBounds {
                id: tooltip_request.id,
                bounds: tooltip_bounds,
            });
            return Some(element);
        }
        None
    }

    fn prepaint_deferred_draws(&mut self, cx: &mut App) {
        assert_eq!(self.element_id_stack.len(), 0);

        // Process deferred draws in multiple rounds to support nesting.
        // Each round processes all current deferred draws, which may push new ones.
        //
        // The draws are processed in place rather than being moved out of
        // `next_frame.deferred_draws`: `prepaint_index` snapshots that vector's
        // length, so any prepaint range recorded during a round (view caches,
        // nested deferred draws) must index the same vector `reuse_prepaint`
        // slices on the next frame. Moving the draws out and re-appending them
        // shifts the indices of nested draws, causing reused subtrees to graft
        // the wrong deferred draws and panic in the dispatch tree.
        let mut round_start = 0;
        let mut depth = 0;
        loop {
            let round_end = self.next_frame.deferred_draws.len();
            if round_start == round_end {
                break;
            }
            // Limit maximum nesting depth to prevent infinite loops.
            //
            // vue-native fork: 64, not 10. An embedder that paints CSS
            // stacking contexts defers one level per out-of-flow ancestor, and
            // a round costs one pass over the draws it adds; the paint order
            // does not depend on rounds (`DeferredDraw::order`).
            assert!(depth < 64, "Exceeded maximum (64) deferred depth");
            depth += 1;

            // Sort this round by priority.
            let mut traversal_order = (round_start..round_end).collect::<SmallVec<[usize; 8]>>();
            {
                let draws = &self.next_frame.deferred_draws;
                traversal_order.sort_by(|a, b| draws[*a].order().cmp(&draws[*b].order()));
            }

            for deferred_draw_ix in traversal_order {
                let (
                    element,
                    parent_node,
                    current_view,
                    rem_size,
                    absolute_offset,
                    element_transform,
                    element_opacity,
                    light_limit,
                    content_mask,
                    vn_clip,
                    vn_scope,
                    prepaint_range,
                ) = {
                    let deferred_draw = &mut self.next_frame.deferred_draws[deferred_draw_ix];
                    self.element_id_stack
                        .clone_from(&deferred_draw.element_id_stack);
                    self.text_style_stack
                        .clone_from(&deferred_draw.text_style_stack);
                    (
                        deferred_draw.element.take(),
                        deferred_draw.parent_node,
                        deferred_draw.current_view,
                        deferred_draw.rem_size,
                        deferred_draw.absolute_offset,
                        deferred_draw.element_transform,
                        deferred_draw.element_opacity,
                        deferred_draw.vn_light_limit,
                        deferred_draw.content_mask,
                        deferred_draw.vn_clip.clone(),
                        deferred_draw.vn_scope.clone(),
                        deferred_draw.prepaint_range.clone(),
                    )
                };
                self.next_frame.dispatch_tree.set_active_node(parent_node);
                // vue-native fork: the element's accessibility nodes go under
                // the node it was deferred from, not the window root.
                let a11y_parent = self.next_frame.deferred_draws[deferred_draw_ix]
                    .a11y_parent
                    .filter(|&p| p != a11y::ROOT_NODE_ID && self.a11y.is_active());

                let prepaint_start = self.prepaint_index();
                if let Some(mut element) = element {
                    if let Some(parent) = a11y_parent {
                        self.a11y.nodes.begin_adopted(parent);
                    }
                    let outer_light = self.vn_light_limit;
                    self.vn_put_light_limit(light_limit);
                    let ((), accessed_entities) = cx.detect_accessed_entities(|cx| {
                        self.with_rendered_view(current_view, |window| {
                            window.with_rem_size(Some(rem_size), |window| {
                                // Masks are captured before transforms, in window space.
                                window.with_content_mask(content_mask, |window| {
                                    window.vn_with_absolute_clip_stack(vn_clip, |window| {
                                        window.with_absolute_element_opacity(
                                            element_opacity,
                                            |window| {
                                                window.with_absolute_element_transform(
                                                    element_transform,
                                                    |window| {
                                                        window.with_absolute_element_offset(
                                                            absolute_offset,
                                                            |window| {
                                                                let outer = mem::replace(
                                                                    &mut window.vn_defer_scope,
                                                                    vn_scope,
                                                                );
                                                                element.prepaint(window, cx);
                                                                window.vn_defer_scope = outer;
                                                            },
                                                        );
                                                    },
                                                );
                                            },
                                        );
                                    });
                                });
                            });
                        });
                    });
                    self.vn_put_light_limit(outer_light);
                    if a11y_parent.is_some() {
                        self.a11y.nodes.end_adopted();
                    }
                    self.next_frame.deferred_draws[deferred_draw_ix].accessed_entities =
                        accessed_entities;
                    self.next_frame.deferred_draws[deferred_draw_ix].element = Some(element);
                } else {
                    cx.entities.extend_accessed(
                        self.next_frame.deferred_draws[deferred_draw_ix]
                            .accessed_entities
                            .iter()
                            .copied(),
                    );
                    self.reuse_prepaint(prepaint_range);
                }
                let prepaint_end = self.prepaint_index();
                self.next_frame.deferred_draws[deferred_draw_ix].prepaint_range =
                    prepaint_start..prepaint_end;
            }

            self.element_id_stack.clear();
            self.text_style_stack.clear();
            round_start = round_end;
        }
    }

    fn paint_deferred_draws(&mut self, cx: &mut App) {
        let _profile = crate::native_profiling::current_span("paint", "GPUI paint deferred draws");
        assert_eq!(self.element_id_stack.len(), 0);

        // Paint all deferred draws in priority order.
        // Since prepaint has already processed nested deferreds, we just paint them all.
        if self.next_frame.deferred_draws.len() == 0 {
            return;
        }

        // vue-native fork: the draws stay in place, since a `VnDeferScope`
        // painting among them looks its own draws up.
        let traversal_order = self.deferred_draw_traversal_order();
        for deferred_draw_ix in traversal_order {
            let draw = &self.next_frame.deferred_draws[deferred_draw_ix];
            // A replayed one was painted by its scope's replay.
            if let Some(scope) = &draw.vn_scope
                && (self.vn_scopes_painted.contains(&scope.id) || draw.element.is_none())
            {
                continue;
            }
            self.vn_paint_deferred_draw(deferred_draw_ix, None, cx);
        }
        self.element_id_stack.clear();
        self.text_style_stack.clear();
    }

    /// Paints the deferred draw `ix`. In a scope, `scope` is the absolute
    /// opacity the scope's content group took off, and the clip stack it is
    /// inside of.
    fn vn_paint_deferred_draw(
        &mut self,
        ix: usize,
        scope: Option<(f32, Option<Arc<crate::VnClipNode>>)>,
        cx: &mut App,
    ) {
        let deferred_draw = &mut self.next_frame.deferred_draws[ix];
        self.element_id_stack
            .clone_from(&deferred_draw.element_id_stack);
        // vue-native fork: the text style too, as the prepaint side does.
        // Without it a deferred element that reads `Window::text_style` in
        // PAINT read the default, not what its ancestors set: an inline
        // `<svg>` tinted by the inherited `color` painted black when it was
        // `position: absolute` (m26 client sweep #36).
        self.text_style_stack
            .clone_from(&deferred_draw.text_style_stack);
        self.next_frame
            .dispatch_tree
            .set_active_node(deferred_draw.parent_node);

        let deferred_draw = &mut self.next_frame.deferred_draws[ix];
        let content_mask = deferred_draw.content_mask;
        let element_transform = deferred_draw.element_transform;
        let (element_opacity, base) = match &scope {
            Some((opacity, base)) => (
                (deferred_draw.element_opacity / opacity).min(1.),
                base.as_ref(),
            ),
            None => (deferred_draw.element_opacity, None),
        };
        let light_limit = deferred_draw.vn_light_limit;
        let vn_clip = deferred_draw.vn_clip.clone();
        let view = deferred_draw.current_view;
        let rem_size = deferred_draw.rem_size;
        let paint_range = deferred_draw.paint_range.clone();
        let mut element = deferred_draw.element.take();

        let paint_start = self.paint_index();
        if let Some(element) = element.as_mut() {
            let outer_light = self.vn_light_limit;
            self.vn_put_light_limit(light_limit);
            let ((), accessed_entities) = cx.detect_accessed_entities(|cx| {
                self.with_rendered_view(view, |window| {
                    // Reopen inherited clipping and transforms in their original order.
                    window.with_content_mask(content_mask, |window| {
                        window.vn_reopen_clip_layers(vn_clip, base, cx, |window, cx| {
                            window.with_absolute_element_opacity(element_opacity, |window| {
                                window.with_absolute_element_transform(
                                    element_transform,
                                    |window| {
                                        window.with_rem_size(Some(rem_size), |window| {
                                            element.paint(window, cx);
                                        });
                                    },
                                );
                            });
                        });
                    });
                });
            });
            self.vn_put_light_limit(outer_light);
            self.next_frame.deferred_draws[ix]
                .accessed_entities
                .extend(accessed_entities);
        } else {
            self.reuse_paint(paint_range);
        }
        let paint_end = self.paint_index();
        let deferred_draw = &mut self.next_frame.deferred_draws[ix];
        deferred_draw.element = element;
        deferred_draw.paint_range = paint_start..paint_end;
    }

    /// vue-native fork: paints the draws deferred from inside the content
    /// effect of element `id` ([`VnDeferScope`]) in their stacking order,
    /// into its content group, whose absolute opacity was `opacity`.
    fn vn_paint_scope(&mut self, id: u64, opacity: f32, cx: &mut App) {
        if id == 0 || !self.vn_scopes_painted.insert(id) {
            return;
        }
        let mut order: SmallVec<[usize; 8]> = self
            .next_frame
            .deferred_draws
            .iter()
            .enumerate()
            .filter(|(_, draw)| draw.vn_scope.as_ref().is_some_and(|scope| scope.id == id))
            .map(|(ix, _)| ix)
            .collect();
        if order.is_empty() {
            return;
        }
        let draws = &self.next_frame.deferred_draws;
        order.sort_by(|a, b| draws[*a].order().cmp(&draws[*b].order()));
        let element_id_stack = self.element_id_stack.clone();
        let text_style_stack = self.text_style_stack.clone();
        let active_node = self.next_frame.dispatch_tree.active_node_id();
        for ix in order {
            let base = self.next_frame.deferred_draws[ix]
                .vn_scope
                .as_ref()
                .and_then(|scope| scope.clip.clone());
            self.vn_paint_deferred_draw(ix, Some((opacity, base)), cx);
        }
        self.element_id_stack = element_id_stack;
        self.text_style_stack = text_style_stack;
        if let Some(node) = active_node {
            self.next_frame.dispatch_tree.set_active_node(node);
        }
    }

    /// vue-native fork: draws deferred in `f` belong to the content effect of
    /// element `id` (0: none), which paints them ([`VnDeferScope`]).
    pub fn vn_with_defer_scope<R>(&mut self, id: u64, f: impl FnOnce(&mut Self) -> R) -> R {
        if id == 0 {
            return f(self);
        }
        let scope = VnDeferScope {
            id,
            clip: self.vn_clip_stack.clone(),
        };
        let previous = self.vn_defer_scope.replace(scope);
        let result = f(self);
        self.vn_defer_scope = previous;
        result
    }

    fn deferred_draw_traversal_order(&mut self) -> SmallVec<[usize; 8]> {
        let deferred_count = self.next_frame.deferred_draws.len();
        let mut sorted_indices = (0..deferred_count).collect::<SmallVec<[_; 8]>>();
        let draws = &self.next_frame.deferred_draws;
        sorted_indices.sort_by(|a, b| draws[*a].order().cmp(&draws[*b].order()));
        sorted_indices
    }

    /// vue-native fork: fills [`Frame::vn_hit_order`] once prepaint is done.
    /// `deferred_hitboxes` is the range of hitbox indices the deferred draws'
    /// prepaint inserted. Everything before it (the root tree, the inspector)
    /// paints first and everything after it (a prompt, a drag, a tooltip)
    /// paints last, as inserted; inside it, each draw's hitboxes go where the
    /// draw paints. A draw's range never contains a nested draw's, which
    /// prepaints in a later round.
    fn compute_hit_order(&mut self, deferred_hitboxes: Range<usize>) {
        let frame = &mut self.next_frame;
        frame.vn_hit_order.clear();
        if deferred_hitboxes.is_empty() {
            return;
        }
        let mut order: Vec<u32> = Vec::with_capacity(frame.hitboxes.len());
        order.extend(0..deferred_hitboxes.start as u32);
        let mut traversal = (0..frame.deferred_draws.len()).collect::<Vec<_>>();
        let draws = &frame.deferred_draws;
        traversal.sort_by(|a, b| draws[*a].order().cmp(&draws[*b].order()));
        for ix in traversal {
            let range = &draws[ix].prepaint_range;
            let (start, end) = (range.start.hitboxes_index, range.end.hitboxes_index);
            // Draws replayed from a cached view outside this frame's
            // deferred pass hold ranges of the frame they were recorded in.
            if start >= deferred_hitboxes.start && end <= deferred_hitboxes.end && start < end {
                order.extend(start as u32..end as u32);
            }
        }
        order.extend(deferred_hitboxes.end as u32..frame.hitboxes.len() as u32);
        // Anything a draw's range did not account for keeps insertion order
        // rather than vanishing from the hit test.
        if order.len() != frame.hitboxes.len() {
            return;
        }
        frame.vn_hit_order = order;
    }

    pub(crate) fn prepaint_index(&self) -> PrepaintStateIndex {
        PrepaintStateIndex {
            hitboxes_index: self.next_frame.hitboxes.len(),
            // vue-native fork.
            vn_tagged_hitboxes_index: self.next_frame.vn_tagged_hitboxes.len(),
            tooltips_index: self.next_frame.tooltip_requests.len(),
            deferred_draws_index: self.next_frame.deferred_draws.len(),
            dispatch_tree_index: self.next_frame.dispatch_tree.len(),
            accessed_element_states_index: self.next_frame.accessed_element_states.len(),
            line_layout_index: self.text_system.layout_index(),
        }
    }

    pub(crate) fn reuse_prepaint(&mut self, range: Range<PrepaintStateIndex>) {
        self.next_frame.hitboxes.extend(
            self.rendered_frame.hitboxes[range.start.hitboxes_index..range.end.hitboxes_index]
                .iter()
                .cloned(),
        );
        // vue-native fork: the tags travel with the hitboxes they name. Without
        // this line a cached subtree keeps its hitboxes — so it still hovers and
        // still takes clicks — while `Window::tagged_hitbox` answers `None` for
        // every node inside it, which is what the embedder's element picker,
        // highlight overlay and `:hover` reporting are built on.
        self.next_frame.vn_tagged_hitboxes.extend(
            self.rendered_frame.vn_tagged_hitboxes
                [range.start.vn_tagged_hitboxes_index..range.end.vn_tagged_hitboxes_index]
                .iter()
                .cloned(),
        );
        self.next_frame.tooltip_requests.extend(
            self.rendered_frame.tooltip_requests
                [range.start.tooltips_index..range.end.tooltips_index]
                .iter_mut()
                .map(|request| request.take()),
        );
        self.next_frame.accessed_element_states.extend(
            self.rendered_frame.accessed_element_states[range.start.accessed_element_states_index
                ..range.end.accessed_element_states_index]
                .iter()
                .map(|(id, type_id)| (id.clone(), *type_id)),
        );
        self.text_system
            .reuse_layouts(range.start.line_layout_index..range.end.line_layout_index);

        let reused_subtree = self.next_frame.dispatch_tree.reuse_subtree(
            range.start.dispatch_tree_index..range.end.dispatch_tree_index,
            &mut self.rendered_frame.dispatch_tree,
            self.focus,
        );

        if reused_subtree.contains_focus() {
            self.next_frame.focus = self.focus;
        }

        self.next_frame.deferred_draws.extend(
            self.rendered_frame.deferred_draws
                [range.start.deferred_draws_index..range.end.deferred_draws_index]
                .iter()
                .map(|deferred_draw| DeferredDraw {
                    current_view: deferred_draw.current_view,
                    parent_node: reused_subtree.refresh_node_id(deferred_draw.parent_node),
                    element_id_stack: deferred_draw.element_id_stack.clone(),
                    text_style_stack: deferred_draw.text_style_stack.clone(),
                    content_mask: deferred_draw.content_mask,
                    rem_size: deferred_draw.rem_size,
                    priority: deferred_draw.priority,
                    element: None,
                    absolute_offset: deferred_draw.absolute_offset,
                    element_transform: deferred_draw.element_transform,
                    a11y_parent: deferred_draw.a11y_parent,
                    vn_stack: deferred_draw.vn_stack.clone(),
                    element_opacity: deferred_draw.element_opacity,
                    vn_light_limit: deferred_draw.vn_light_limit,
                    vn_clip: deferred_draw.vn_clip.clone(),
                    vn_scope: deferred_draw.vn_scope.clone(),
                    prepaint_range: deferred_draw.prepaint_range.clone(),
                    paint_range: deferred_draw.paint_range.clone(),
                    accessed_entities: deferred_draw.accessed_entities.clone(),
                }),
        );
    }

    pub(crate) fn paint_index(&self) -> PaintIndex {
        PaintIndex {
            scene_index: self.next_frame.scene.len(),
            #[cfg(any(test, feature = "test-support"))]
            debug_bounds_index: self.next_frame.debug_bounds_records.len(),
            mouse_listeners_index: self.next_frame.mouse_listeners.len(),
            input_handlers_index: self.next_frame.input_handlers.len(),
            cursor_styles_index: self.next_frame.cursor_styles.len(),
            window_control_hitboxes_index: self.next_frame.window_control_hitboxes.len(),
            accessed_element_states_index: self.next_frame.accessed_element_states.len(),
            tab_handle_index: self.next_frame.tab_stops.paint_index(),
            line_layout_index: self.text_system.layout_index(),
        }
    }

    pub(crate) fn reuse_paint(&mut self, range: Range<PaintIndex>) {
        // Cached elements still exist in the frame even when their paint methods don't run.
        #[cfg(any(test, feature = "test-support"))]
        for (selector, bounds) in &self.rendered_frame.debug_bounds_records
            [range.start.debug_bounds_index..range.end.debug_bounds_index]
        {
            self.next_frame
                .record_debug_bounds(selector.clone(), *bounds);
        }
        // Caption areas are paint output just like listeners and cursors.
        // Dropping this span makes a retained titlebar stop dragging, and
        // loses NoDrag cutouts when only an ancestor repaints.
        self.next_frame.window_control_hitboxes.extend(
            self.rendered_frame.window_control_hitboxes[range.start.window_control_hitboxes_index
                ..range.end.window_control_hitboxes_index]
                .iter()
                .cloned(),
        );
        self.next_frame.cursor_styles.extend(
            self.rendered_frame.cursor_styles
                [range.start.cursor_styles_index..range.end.cursor_styles_index]
                .iter()
                .cloned(),
        );
        self.next_frame.input_handlers.extend(
            self.rendered_frame.input_handlers
                [range.start.input_handlers_index..range.end.input_handlers_index]
                .iter_mut()
                .map(|handler| handler.take()),
        );
        self.next_frame.mouse_listeners.extend(
            self.rendered_frame.mouse_listeners
                [range.start.mouse_listeners_index..range.end.mouse_listeners_index]
                .iter_mut()
                .map(|listener| listener.take()),
        );
        self.next_frame.accessed_element_states.extend(
            self.rendered_frame.accessed_element_states[range.start.accessed_element_states_index
                ..range.end.accessed_element_states_index]
                .iter()
                .map(|(id, type_id)| (id.clone(), *type_id)),
        );
        self.next_frame.tab_stops.replay(
            &self.rendered_frame.tab_stops.insertion_history
                [range.start.tab_handle_index..range.end.tab_handle_index],
        );

        self.text_system
            .reuse_layouts(range.start.line_layout_index..range.end.line_layout_index);
        self.next_frame.scene.replay(
            range.start.scene_index..range.end.scene_index,
            &self.rendered_frame.scene,
        );
    }

    /// Push a text style onto the stack, and call a function with that style active.
    /// Use [`Window::text_style`] to get the current, combined text style. This method
    /// should only be called as part of element drawing.
    pub fn with_text_style<F, R>(&mut self, style: Option<TextStyleRefinement>, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        self.invalidator.debug_assert_paint_or_prepaint();
        if let Some(style) = style {
            self.text_style_stack.push(style);
            let result = f(self);
            self.text_style_stack.pop();
            result
        } else {
            f(self)
        }
    }

    /// Updates the cursor style at the platform level. This method should only be called
    /// during the paint phase of element drawing.
    pub fn set_cursor_style(&mut self, style: CursorStyle, hitbox: &Hitbox) {
        self.invalidator.debug_assert_paint();
        self.next_frame.cursor_styles.push(CursorStyleRequest {
            hitbox_id: Some(hitbox.id),
            style,
        });
    }

    /// Updates the cursor style for the entire window at the platform level. A cursor
    /// style using this method will have precedence over any cursor style set using
    /// `set_cursor_style`. This method should only be called during the paint
    /// phase of element drawing.
    pub fn set_window_cursor_style(&mut self, style: CursorStyle) {
        self.invalidator.debug_assert_paint();
        self.next_frame.cursor_styles.push(CursorStyleRequest {
            hitbox_id: None,
            style,
        })
    }

    /// Sets a tooltip to be rendered for the upcoming frame. This method should only be called
    /// during the paint phase of element drawing.
    pub fn set_tooltip(&mut self, tooltip: AnyTooltip) -> TooltipId {
        self.invalidator.debug_assert_prepaint();
        let id = TooltipId(post_inc(&mut self.next_tooltip_id.0));
        self.next_frame
            .tooltip_requests
            .push(Some(TooltipRequest { id, tooltip }));
        id
    }

    /// Invoke the given function with the given content mask after intersecting it
    /// with the current mask. This method should only be called during element drawing.
    // This function is called in a highly recursive manner in editor
    // prepainting, make sure its inlined to reduce the stack burden
    #[inline]
    pub fn with_content_mask<R>(
        &mut self,
        mask: Option<ContentMask<Pixels>>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();
        if let Some(mask) = mask {
            // A clip rect is expressed in the element's OWN frame, and the
            // element may be transformed — so the rect has to be mapped into
            // window space before it can be intersected with an ancestor's.
            // Without this a `transform: translate(-50%, -50%)` element paints
            // its subtree half a box away from the region it clips it to, and
            // everything that lands outside the old, unmoved rect disappears.
            // (reka's dialog is exactly that shape: `fixed top-1/2 left-1/2
            // translate-x-[-50%] translate-y-[-50%]` with a scrolling body
            // inside, and it came up as a black slab with one stray line of
            // text in the corner where the two rects happened to overlap.)
            //
            // Exact for a translation; a rotation or scale gives the axis-
            // aligned bounding box of the mapped rect, which is a superset — a
            // clip that shows a little too much rather than one that hides
            // content that should be visible. (vue-native fork: the corner
            // radii map along; `transform_mask` says when they survive.)
            let mask = transform_mask(self.element_transform, mask, self.scale_factor);
            let mask = mask.intersect(&self.content_mask());
            self.content_mask_stack.push(mask);
            let result = f(self);
            self.content_mask_stack.pop();
            result
        } else {
            f(self)
        }
    }

    /// vue-native fork: runs `f` under a `clip-path` that is no rounded
    /// rectangle ([`crate::Style::vn_clip_outline`]), laid out in the
    /// element's own frame. The outline is flattened through the transform in
    /// force into window device pixels and pushed on the clip stack, which
    /// every hitbox inserted in `f` takes (prepaint). While painting, `f`'s
    /// primitives also go into an isolated layer that the renderer composites
    /// through the shape ([`crate::Scene::vn_push_isolation`]). The caller
    /// pushes the outline's box as a content mask around this, which culls.
    pub fn vn_with_clip_shape<R>(
        &mut self,
        outline: Option<&crate::VnClipOutline>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let Some(outline) = outline else {
            return f(self);
        };
        let geometry = Arc::new(crate::VnClipGeometry::new(
            outline,
            self.scale_factor,
            self.element_transform,
        ));
        let node = Arc::new(crate::VnClipNode {
            geometry,
            color_matrix: None,
            capture: None,
            mask: None,
            parent: self.vn_clip_stack.clone(),
        });
        let previous = self.vn_clip_stack.replace(node.clone());
        let result = self.vn_with_clip_layer(&node, f);
        self.vn_clip_stack = previous;
        result
    }

    /// Applies an SVG color matrix to the entire painted subtree. The same
    /// stack node is retained in prepaint so deferred descendants reopen it.
    pub fn vn_with_color_matrix<R>(
        &mut self,
        matrix: Option<crate::VnColorMatrix>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let Some(matrix) = matrix else { return f(self) };
        let bounds = self.snapped_content_mask().bounds;
        let left = bounds.origin.x.0;
        let top = bounds.origin.y.0;
        let right = left + bounds.size.width.0;
        let bottom = top + bounds.size.height.0;
        let geometry = Arc::new(crate::VnClipGeometry {
            fill_rule: crate::VnFillRule::NonZero,
            segments: vec![
                [left, top, right, top],
                [right, top, right, bottom],
                [right, bottom, left, bottom],
                [left, bottom, left, top],
            ],
            bounds,
        });
        let node = Arc::new(crate::VnClipNode {
            geometry,
            color_matrix: Some(matrix),
            capture: None,
            mask: None,
            parent: self.vn_clip_stack.clone(),
        });
        let previous = self.vn_clip_stack.replace(node.clone());
        let result = self.vn_with_clip_layer(&node, f);
        self.vn_clip_stack = previous;
        result
    }

    /// Resolve a text brush once at its owner, before descendant overflow masks.
    ///
    /// vue-native fork: its backgrounds are the owner's, so they are clipped at the owner's light
    /// limit ([`Window::vn_with_light_limit`]), whatever limit the text painted with it has.
    pub fn vn_text_paint(
        &self,
        mut fill: crate::VnTextFill,
        bounds: Bounds<Pixels>,
    ) -> Arc<crate::VnTextPaint> {
        if let Some(limit) = self.next_frame.scene.vn_light_limit {
            for background in &mut fill.backgrounds {
                background.vn_clip_light(limit);
            }
        }
        let x = bounds.origin.x.0;
        let y = bounds.origin.y.0;
        let right = x + bounds.size.width.0;
        let bottom = y + bounds.size.height.0;
        let outline = crate::VnClipOutline {
            fill_rule: crate::VnFillRule::NonZero,
            verbs: vec![
                crate::VnPathVerb::MoveTo([x, y]),
                crate::VnPathVerb::LineTo([right, y]),
                crate::VnPathVerb::LineTo([right, bottom]),
                crate::VnPathVerb::LineTo([x, bottom]),
                crate::VnPathVerb::Close,
            ],
        };
        let m = self
            .element_transform
            .inverse()
            .unwrap_or_else(TransformationMatrix::unit);
        Arc::new(crate::VnTextPaint {
            fill,
            bounds: [x, y, bounds.size.width.0, bounds.size.height.0],
            inverse: [
                m.rotation_scale[0][0],
                m.rotation_scale[0][1],
                m.rotation_scale[1][0],
                m.rotation_scale[1][1],
                m.translation[0],
                m.translation[1],
            ],
            scale_factor: self.scale_factor,
            geometry: Arc::new(crate::VnClipGeometry::new(
                &outline,
                self.scale_factor,
                self.element_transform,
            )),
            content_mask: self.snapped_content_mask(),
        })
    }

    /// Paint only glyph alpha into the owner's shared mask. Child overflow
    /// masks still apply to their sprites without clipping later sibling glyphs.
    pub fn vn_with_text_mask<R>(
        &mut self,
        paint: Arc<crate::VnTextPaint>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.next_frame.scene.vn_push_isolation(crate::VnIsolation {
            geometry: paint.geometry.clone(),
            color_matrix: None,
            content_mask: paint.content_mask,
            text_paint: Some(paint),
            capture: None,
        });
        let result = f(self);
        self.next_frame.scene.vn_pop_isolation();
        result
    }

    /// vue-native fork: CSS `mask`. While painting, `f` goes into an isolated
    /// layer cut to the border box `bounds`, composited multiplied by the alpha
    /// (or luminance) of what the mask paints over `bounds`. The mask is on the
    /// clip stack meanwhile, in prepaint too, so a deferred descendant paints
    /// through it again ([`Window::vn_reopen_clip_layers`]).
    pub fn vn_with_mask<R>(
        &mut self,
        mask: Option<&crate::VnMask>,
        bounds: Bounds<Pixels>,
        cx: &mut App,
        f: impl FnOnce(&mut Self, &mut App) -> R,
    ) -> R {
        let Some(mask) = mask.filter(|mask| mask.paint.is_some()) else {
            return f(self, cx);
        };
        let node = Arc::new(crate::VnClipNode {
            geometry: self.vn_box_geometry(bounds),
            color_matrix: None,
            capture: None,
            mask: Some(crate::VnClipMask {
                mask: mask.clone(),
                bounds,
                transform: self.element_transform,
            }),
            parent: self.vn_clip_stack.clone(),
        });
        let previous = self.vn_clip_stack.replace(node.clone());
        let result = if self.invalidator.is_painting() {
            let content_mask = self.snapped_content_mask();
            self.next_frame.scene.vn_push_isolation(crate::VnIsolation {
                geometry: node.geometry.clone(),
                color_matrix: None,
                text_paint: None,
                content_mask,
                capture: None,
            });
            let result = f(self, cx);
            self.vn_paint_mask(&node, cx);
            self.next_frame.scene.vn_pop_isolation();
            result
        } else {
            f(self, cx)
        };
        self.vn_clip_stack = previous;
        result
    }

    /// Ends the content of `node`'s open layer with its mask, if it has one.
    fn vn_paint_mask(&mut self, node: &crate::VnClipNode, cx: &mut App) {
        let Some(clip) = &node.mask else { return };
        let Some(paint) = clip.mask.paint.clone() else {
            return;
        };
        self.next_frame.scene.vn_begin_mask(clip.mask.luminance);
        // The content already carries the element's opacity; the mask must not
        // apply it a second time.
        let opacity = mem::replace(&mut self.element_opacity, 1.);
        let tint = mem::replace(&mut self.element_image_tint, Hsla::transparent_black());
        let transform = mem::replace(&mut self.element_transform, clip.transform);
        paint(clip.bounds, None, self, cx);
        self.element_opacity = opacity;
        self.element_image_tint = tint;
        self.element_transform = transform;
    }

    /// The border box `bounds` as a clip shape through the element transform.
    fn vn_box_geometry(&self, bounds: Bounds<Pixels>) -> Arc<crate::VnClipGeometry> {
        let (x, y) = (bounds.origin.x.0, bounds.origin.y.0);
        let (right, bottom) = (x + bounds.size.width.0, y + bounds.size.height.0);
        let outline = crate::VnClipOutline {
            fill_rule: crate::VnFillRule::NonZero,
            verbs: vec![
                crate::VnPathVerb::MoveTo([x, y]),
                crate::VnPathVerb::LineTo([right, y]),
                crate::VnPathVerb::LineTo([right, bottom]),
                crate::VnPathVerb::LineTo([x, bottom]),
                crate::VnPathVerb::Close,
            ],
        };
        Arc::new(crate::VnClipGeometry::new(
            &outline,
            self.scale_factor,
            self.element_transform,
        ))
    }

    /// vue-native fork: `f` inside an isolated layer for `node`'s shape when
    /// painting, and as it is otherwise.
    fn vn_with_clip_layer<R>(
        &mut self,
        node: &Arc<crate::VnClipNode>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        if !self.invalidator.is_painting() {
            return f(self);
        }
        let content_mask = self.snapped_content_mask();
        self.next_frame.scene.vn_push_isolation(crate::VnIsolation {
            geometry: node.geometry.clone(),
            color_matrix: node.color_matrix,
            text_paint: None,
            content_mask,
            capture: node.capture,
        });
        let result = f(self);
        self.next_frame.scene.vn_pop_isolation();
        result
    }

    /// vue-native fork: `f` with the clip stack set to `clip`, as a deferred
    /// draw's prepaint re-enters the clips it was deferred from inside.
    fn vn_with_absolute_clip_stack<R>(
        &mut self,
        clip: Option<Arc<crate::VnClipNode>>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let previous = mem::replace(&mut self.vn_clip_stack, clip);
        let result = f(self);
        self.vn_clip_stack = previous;
        result
    }

    /// vue-native fork: a deferred draw's paint, inside an isolated layer for
    /// each clip shape it was deferred from inside, the outermost first. It
    /// paints after the clipped ancestor closed its own layer, so it is
    /// composited through the same shapes on its own. Painted inside a
    /// [`VnDeferScope`], it reopens only the shapes inside the scope's `base`.
    fn vn_reopen_clip_layers<R>(
        &mut self,
        clip: Option<Arc<crate::VnClipNode>>,
        base: Option<&Arc<crate::VnClipNode>>,
        cx: &mut App,
        f: impl FnOnce(&mut Self, &mut App) -> R,
    ) -> R {
        let Some(innermost) = clip.clone() else {
            return self.vn_with_absolute_clip_stack(None, |window| f(window, cx));
        };
        let chain = crate::VnClipNode::inside_of(&innermost, base);
        self.vn_with_absolute_clip_stack(clip, |window| {
            for node in &chain {
                let content_mask = window.snapped_content_mask();
                window
                    .next_frame
                    .scene
                    .vn_push_isolation(crate::VnIsolation {
                        geometry: node.geometry.clone(),
                        color_matrix: node.color_matrix,
                        text_paint: None,
                        content_mask,
                        capture: node.capture,
                    });
            }
            let result = f(window, cx);
            for node in chain.iter().rev() {
                window.vn_paint_mask(node, cx);
                window.next_frame.scene.vn_pop_isolation();
            }
            result
        })
    }

    /// vue-native fork: `f` paints into the snapshot `id` rather than the
    /// page: untransformed, unclipped by its ancestors and at full opacity,
    /// in a group the renderer draws first and keeps
    /// ([`crate::Scene::vn_captures`]). `bounds` and `own` (the element's
    /// transform) are what the capture reports of the element.
    pub fn vn_with_capture<R>(
        &mut self,
        id: Option<u64>,
        bounds: Bounds<Pixels>,
        own: TransformationMatrix,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let Some(id) = id else { return f(self) };
        let scale_factor = self.scale_factor();
        let viewport = Bounds {
            origin: Point::default(),
            size: self.viewport_size,
        };
        let device = viewport.scale(scale_factor);
        let info = crate::VnCaptureInfo {
            id,
            border_box: bounds.scale(scale_factor),
            transform: self.element_transform.compose(own),
        };
        let node = Arc::new(crate::VnClipNode {
            geometry: Arc::new(crate::VnClipGeometry::rect(device)),
            color_matrix: None,
            capture: Some(info),
            mask: None,
            parent: None,
        });
        let previous_clip = self.vn_clip_stack.replace(node.clone());
        self.content_mask_stack.push(ContentMask::rect(viewport));
        let result = self.with_absolute_element_transform(TransformationMatrix::unit(), |window| {
            window.with_absolute_element_opacity(1., |window| {
                if !window.invalidator.is_painting() {
                    return f(window);
                }
                window
                    .next_frame
                    .scene
                    .vn_push_isolation(crate::VnIsolation {
                        geometry: node.geometry.clone(),
                        color_matrix: None,
                        text_paint: None,
                        content_mask: ContentMask::rect(device),
                        capture: Some(info),
                    });
                let result = f(window);
                window.next_frame.scene.vn_pop_isolation();
                result
            })
        });
        self.content_mask_stack.pop();
        self.vn_clip_stack = previous_clip;
        result
    }

    /// vue-native fork: `f` paints into an isolated group composited
    /// source-over, so what blends inside it blends with the group only.
    pub fn vn_with_isolation<R>(&mut self, isolate: bool, f: impl FnOnce(&mut Self) -> R) -> R {
        if !isolate || !self.invalidator.is_painting() {
            return f(self);
        }
        let device = Bounds {
            origin: Point::default(),
            size: self.viewport_size,
        }
        .scale(self.scale_factor());
        let content_mask = self.snapped_content_mask();
        self.next_frame.scene.vn_push_isolation(crate::VnIsolation {
            geometry: Arc::new(crate::VnClipGeometry::rect(device)),
            color_matrix: None,
            text_paint: None,
            content_mask,
            capture: None,
        });
        let result = f(self);
        self.next_frame.scene.vn_pop_isolation();
        result
    }

    /// vue-native fork: draws the snapshot `id` so that the border box it
    /// captured fills `bounds`, through the transform and opacity in force.
    /// Ink outside the border box scales along. Nothing is drawn for a
    /// snapshot the renderer does not hold.
    pub fn vn_paint_snapshot(&mut self, id: u64, bounds: Bounds<Pixels>, plus_lighter: bool) {
        self.invalidator.debug_assert_paint();
        let scale_factor = self.scale_factor();
        let device = bounds.scale(scale_factor);
        if device.size.width.0 <= 0. || device.size.height.0 <= 0. {
            return;
        }
        let Some(inverse) = self.element_transform.inverse() else {
            return;
        };
        let (w, h) = (device.size.width.0, device.size.height.0);
        let [[a, b], [c, d]] = inverse.rotation_scale;
        let [tx, ty] = inverse.translation;
        let (x, y) = (device.origin.x.0, device.origin.y.0);
        let to_unit = [a / w, b / w, (tx - x) / w, c / h, d / h, (ty - y) / h];
        let covered = crate::scene::transformed_bounds(device, self.element_transform);
        let covered = Bounds::from_corners(
            point(
                ScaledPixels(covered.origin.x.0.floor()),
                ScaledPixels(covered.origin.y.0.floor()),
            ),
            point(
                ScaledPixels((covered.origin.x.0 + covered.size.width.0).ceil()),
                ScaledPixels((covered.origin.y.0 + covered.size.height.0).ceil()),
            ),
        );
        let opacity = self.element_opacity;
        let content_mask = self.snapped_content_mask();
        self.next_frame
            .scene
            .vn_insert_snapshot(crate::VnSnapshotPaint {
                id,
                to_unit,
                bounds: covered,
                content_mask,
                opacity,
                plus_lighter,
                in_place: false,
            });
    }

    /// vue-native fork: draws the snapshot `id` where its element was when
    /// captured, through the opacity in force.
    pub fn vn_paint_snapshot_in_place(&mut self, id: u64) {
        self.invalidator.debug_assert_paint();
        let viewport = Bounds {
            origin: Point::default(),
            size: self.viewport_size,
        }
        .scale(self.scale_factor());
        let opacity = self.element_opacity;
        let content_mask = self.snapped_content_mask();
        self.next_frame
            .scene
            .vn_insert_snapshot(crate::VnSnapshotPaint {
                id,
                to_unit: [0.; 6],
                bounds: viewport,
                content_mask,
                opacity,
                plus_lighter: false,
                in_place: true,
            });
    }

    /// vue-native fork: what the last drawn frame knows of capture `id`:
    /// the element's border box and transform in device pixels.
    pub fn vn_capture(&self, id: u64) -> Option<crate::VnCaptureInfo> {
        self.vn_capture_records.get(&id).map(|(info, _)| *info)
    }

    /// vue-native fork: forgets captures; their snapshots stop drawing and
    /// the renderer frees them once no frame paints them.
    pub fn vn_forget_captures(&mut self, ids: &[u64]) {
        for id in ids {
            self.vn_capture_records.remove(id);
        }
    }

    /// vue-native fork: whether this window's renderer keeps snapshots
    /// ([`Window::vn_with_capture`]).
    pub fn vn_supports_snapshots(&self) -> bool {
        self.platform_window.vn_supports_snapshots()
    }

    fn vn_settle_captures(&mut self) {
        let viewport = Bounds {
            origin: Point::default(),
            size: self.viewport_size,
        }
        .scale(self.scale_factor());
        let scene = &mut self.next_frame.scene;
        for capture in &mut scene.vn_captures {
            capture.ink = capture.ink.intersect(&viewport);
            self.vn_capture_records
                .insert(capture.info.id, (capture.info, capture.ink));
        }
        let records = &self.vn_capture_records;
        scene.vn_resolve_snapshots(|id| records.get(&id).copied());
    }

    /// Updates the global element offset relative to the current offset. This is used to implement
    /// scrolling. This method should only be called during the prepaint phase of element drawing.
    pub fn with_element_offset<R>(
        &mut self,
        offset: Point<Pixels>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_prepaint();

        if offset.is_zero() {
            return f(self);
        };

        let abs_offset = self.element_offset() + offset;
        self.with_absolute_element_offset(abs_offset, f)
    }

    /// Updates the global element offset based on the given offset. This is used to implement
    /// drag handles and other manual painting of elements. This method should only be called during
    /// the prepaint phase of element drawing.
    pub fn with_absolute_element_offset<R>(
        &mut self,
        offset: Point<Pixels>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_prepaint();
        self.element_offset_stack.push(offset);
        let result = f(self);
        self.element_offset_stack.pop();
        result
    }

    pub(crate) fn with_element_opacity<R>(
        &mut self,
        opacity: Option<f32>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();

        let Some(opacity) = opacity else {
            return f(self);
        };

        let previous_opacity = self.element_opacity;
        self.element_opacity = previous_opacity * opacity;
        let result = f(self);
        self.element_opacity = previous_opacity;
        result
    }

    /// vue-native fork: every image [`Window::paint_image`] paints inside `f`
    /// is tinted with `tint`: its pixels take the colour by the colour's alpha,
    /// keeping their own alpha. In straight alpha that is
    /// `rgb = mix(rgb, tint.rgb, tint.a)`, `a = a`, which is a canvas filling
    /// the image with `tint` in `source-atop`. A transparent `tint` (the value
    /// outside any scope) leaves an image as it is; an opaque one paints the
    /// image's alpha in that colour, a monochrome emoji in `currentColor`.
    ///
    /// The tile is the same one an untinted paint samples: tinting costs no
    /// upload, and two tints of one image share it.
    pub fn with_image_tint<R>(&mut self, tint: Hsla, f: impl FnOnce(&mut Self) -> R) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();
        let previous = std::mem::replace(&mut self.element_image_tint, tint);
        let result = f(self);
        self.element_image_tint = previous;
        result
    }

    /// vue-native fork: the brightest value, in SDR-white units, that an
    /// [`AtlasTextureKind::PolychromeHdr`] image painted inside `f` reaches; 1.0 outside any
    /// scope. CSS `dynamic-range-limit` applied to the display's headroom.
    pub fn with_image_headroom<R>(&mut self, headroom: f32, f: impl FnOnce(&mut Self) -> R) -> R {
        self.with_image_headroom_mode(headroom, false, f)
    }

    /// Paints half-float surface tiles with signed RGB up to the given headroom.
    pub fn with_signed_image_headroom<R>(
        &mut self,
        headroom: f32,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.with_image_headroom_mode(headroom, true, f)
    }

    fn with_image_headroom_mode<R>(
        &mut self,
        headroom: f32,
        signed: bool,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();
        let headroom = if headroom.is_finite() {
            headroom.max(1.0)
        } else {
            1.0
        };
        let previous = std::mem::replace(&mut self.element_image_headroom, (headroom, signed));
        let result = f(self);
        self.element_image_headroom = previous;
        result
    }

    /// Paints everything `f` paints — this element's own quads, shadows, text
    /// and its whole subtree — through `transformation`, which is composed on
    /// top of whatever an ancestor already pushed.
    ///
    /// This is CSS `transform`'s propagation rule: a transform applies to the
    /// element's rendering and to all of its descendants, and to none of the
    /// layout. Nothing here touches taffy, `bounds`, or the content mask; the
    /// primitives are still emitted in layout coordinates and carry the matrix
    /// for the vertex shader to apply.
    ///
    /// Hitboxes inserted under it record the same matrix, so hit-testing
    /// follows the picture (see [`Frame::hit_test`]).
    ///
    /// The identity is free — it early-returns without touching the field.
    /// Installs `transformation` as THE transform, discarding whatever is on the
    /// stack, for the duration of `f`.
    ///
    /// The deferred-draw replay needs this rather than
    /// [`Window::with_element_transform`]: it re-enters a subtree that was
    /// prepainted somewhere else in the tree, so the transform it has to restore
    /// is absolute, not something to compose onto the current one. Same
    /// reasoning as [`Window::with_absolute_element_offset`].
    pub fn with_absolute_element_transform<R>(
        &mut self,
        transformation: TransformationMatrix,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let previous = mem::replace(&mut self.element_transform, transformation);
        let result = f(self);
        self.element_transform = previous;
        result
    }

    /// vue-native fork: colours painted inside `f` are clipped per channel at `headroom`, in units
    /// of SDR white (2.0 is twice its light), before they reach the scene. It replaces the limit
    /// around it, as an inherited CSS value does; `None` leaves that one in force.
    pub fn vn_with_light_limit<R>(
        &mut self,
        headroom: Option<f32>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let Some(headroom) = headroom else {
            return f(self);
        };
        let outer = self.vn_enter_light_limit(Some(headroom));
        let result = f(self);
        self.vn_leave_light_limit(outer);
        result
    }

    /// vue-native fork: the limit outside every [`Window::vn_with_light_limit`], from the next
    /// frame, or from now when called before anything paints (in a view's `render`). A limit that
    /// is not a finite number bounds nothing.
    pub fn vn_set_light_base(&mut self, headroom: Option<f32>) {
        let headroom = headroom.filter(|h| h.is_finite());
        if !self.vn_light_scoped && !self.invalidator.is_painting() {
            self.vn_put_light_limit(headroom);
        }
        self.vn_light_base = headroom;
    }

    /// vue-native fork: the limit colours painted now are clipped at, and the one outside every
    /// element's: a cached view replays only under both as recorded.
    pub(crate) fn vn_light_limits(&self) -> [Option<f32>; 2] {
        [self.vn_light_limit, self.vn_light_base]
    }

    /// vue-native fork: [`Window::vn_with_light_limit`] as a pair of calls; returns what
    /// [`Window::vn_leave_light_limit`] puts back.
    pub(crate) fn vn_enter_light_limit(&mut self, headroom: Option<f32>) -> (Option<f32>, bool) {
        let outer = (self.vn_light_limit, self.vn_light_scoped);
        if headroom.is_some() {
            self.vn_put_light_limit(headroom);
            self.vn_light_scoped = true;
        }
        outer
    }

    /// vue-native fork: the other half of [`Window::vn_enter_light_limit`].
    pub(crate) fn vn_leave_light_limit(&mut self, (limit, scoped): (Option<f32>, bool)) {
        self.vn_put_light_limit(limit);
        self.vn_light_scoped = scoped;
    }

    /// A limit that is not a finite number bounds nothing.
    pub(crate) fn vn_put_light_limit(&mut self, headroom: Option<f32>) {
        let headroom = headroom.filter(|h| h.is_finite());
        self.vn_light_limit = headroom;
        self.next_frame.scene.vn_light_limit = headroom.map(crate::vn_srgb_encode);
    }

    /// vue-native fork: [`Window::with_absolute_element_transform`] for the
    /// opacity a deferred draw captured where it was deferred from.
    fn with_absolute_element_opacity<R>(
        &mut self,
        opacity: f32,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let previous = mem::replace(&mut self.element_opacity, opacity);
        let result = f(self);
        self.element_opacity = previous;
        result
    }

    /// vue-native fork: composes `transformation` onto the current element
    /// transform (the child's own transform applied first) for the duration of
    /// `f`. A unit transform is free.
    pub fn with_element_transform<R>(
        &mut self,
        transformation: TransformationMatrix,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        if transformation.is_unit() {
            return f(self);
        }
        let previous = self.element_transform;
        // `compose(other)` applies `other` first: the child's own transform
        // runs before the ancestors' — which is what nesting means.
        self.element_transform = previous.compose(transformation);
        let result = f(self);
        self.element_transform = previous;
        result
    }

    /// The current content mask, expressed in the frame the CALLER is drawing in
    /// — i.e. mapped BACK through the CSS `transform` in force.
    ///
    /// Painting code computes a primitive's rectangle in the element's own,
    /// untransformed space (the shader is what applies the matrix), while
    /// [`Window::content_mask`] is a window-space rect. Anything that decides
    /// whether to emit a primitive at all by comparing the two has to bring
    /// them into one frame first, and this is the cheap end to move.
    ///
    /// A singular matrix (`scale(0)`) has no inverse; the element is drawn to
    /// nothing, so the mask is empty and everything is culled.
    pub fn content_mask_in_element_space(&self) -> ContentMask<Pixels> {
        let mask = self.content_mask();
        if self.element_transform.is_unit() {
            return mask;
        }
        match self.element_transform.inverse() {
            Some(inverse) => transform_mask(inverse, mask, self.scale_factor),
            None => ContentMask::rect(Bounds::default()),
        }
    }

    /// The composed transform of the element currently being painted. Identity
    /// unless an ancestor pushed one with [`Window::with_element_transform`].
    #[inline]
    pub fn element_transform(&self) -> TransformationMatrix {
        self.element_transform
    }

    /// Perform prepaint on child elements in a "retryable" manner, so that any side effects
    /// of prepaints can be discarded before prepainting again. This is used to support autoscroll
    /// where we need to prepaint children to detect the autoscroll bounds, then adjust the
    /// element offset and prepaint again. See [`crate::List`] for an example. This method should only be
    /// called during the prepaint phase of element drawing.
    pub fn transact<T, U>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, U>) -> Result<T, U> {
        self.invalidator.debug_assert_prepaint();
        let index = self.prepaint_index();
        let result = f(self);
        if result.is_err() {
            self.next_frame.hitboxes.truncate(index.hitboxes_index);
            // vue-native fork: the tagged boxes (and picks) of the attempt go
            // with its hitboxes, or a retried prepaint records them twice.
            self.next_frame
                .vn_tagged_hitboxes
                .truncate(index.vn_tagged_hitboxes_index);
            self.next_frame
                .tooltip_requests
                .truncate(index.tooltips_index);
            self.next_frame
                .deferred_draws
                .truncate(index.deferred_draws_index);
            self.next_frame
                .dispatch_tree
                .truncate(index.dispatch_tree_index);
            self.next_frame
                .accessed_element_states
                .truncate(index.accessed_element_states_index);
            self.text_system.truncate_layouts(index.line_layout_index);
        }
        result
    }

    /// When you call this method during [`Element::prepaint`], containing elements will attempt to
    /// scroll to cause the specified bounds to become visible. When they decide to autoscroll, they will call
    /// [`Element::prepaint`] again with a new set of bounds. See [`crate::List`] for an example of an element
    /// that supports this method being called on the elements it contains. This method should only be
    /// called during the prepaint phase of element drawing.
    pub fn request_autoscroll(&mut self, bounds: Bounds<Pixels>) {
        self.invalidator.debug_assert_prepaint();
        self.requested_autoscroll = Some(bounds);
    }

    /// This method can be called from a containing element such as [`crate::List`] to support the autoscroll behavior
    /// described in [`Self::request_autoscroll`].
    pub fn take_autoscroll(&mut self) -> Option<Bounds<Pixels>> {
        self.invalidator.debug_assert_prepaint();
        self.requested_autoscroll.take()
    }

    /// Asynchronously load an asset, if the asset hasn't finished loading this will return None.
    /// Your view will be re-drawn once the asset has finished loading.
    ///
    /// Note that the multiple calls to this method will only result in one `Asset::load` call at a
    /// time.
    pub fn use_asset<A: Asset>(&mut self, source: &A::Source, cx: &mut App) -> Option<A::Output> {
        cx.asset_entry::<A>(source).use_by(self.current_view())
    }

    /// Asynchronously load an asset, if the asset hasn't finished loading or doesn't exist this will return None.
    /// Your view will not be re-drawn once the asset has finished loading.
    ///
    /// Note that the multiple calls to this method will only result in one `Asset::load` call at a
    /// time.
    pub fn get_asset<A: Asset>(&mut self, source: &A::Source, cx: &mut App) -> Option<A::Output> {
        cx.fetch_asset::<A>(source)
    }
    /// Obtain the current element offset. This method should only be called during the
    /// prepaint phase of element drawing.
    pub fn element_offset(&self) -> Point<Pixels> {
        self.invalidator.debug_assert_prepaint();
        self.element_offset_stack
            .last()
            .copied()
            .unwrap_or_default()
    }

    /// The opacity the element being painted is shown at: its own and every ancestor's, multiplied.
    /// For embedders that show something of their own under an element and must fade it with the
    /// element. Inside a content-effect group (`--shading` reading the content) it includes the
    /// opacity the group is composited at, which `element_opacity` leaves out. Paint or prepaint only.
    pub fn vn_element_opacity(&self) -> f32 {
        self.element_opacity() * self.vn_group_opacity
    }

    /// Obtain the current element opacity. This method should only be called during the
    /// prepaint phase of element drawing.
    #[inline]
    pub(crate) fn element_opacity(&self) -> f32 {
        self.invalidator.debug_assert_paint_or_prepaint();
        self.element_opacity
    }

    /// Obtain the current content mask. This method should only be called during element drawing.
    pub fn content_mask(&self) -> ContentMask<Pixels> {
        self.invalidator.debug_assert_paint_or_prepaint();
        self.content_mask_stack.last().cloned().unwrap_or_else(|| {
            ContentMask::rect(Bounds {
                origin: Point::default(),
                size: self.viewport_size,
            })
        })
    }

    /// Provide elements in the called function with a new namespace in which their identifiers must be unique.
    /// This can be used within a custom element to distinguish multiple sets of child elements.
    pub fn with_element_namespace<R>(
        &mut self,
        element_id: impl Into<ElementId>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.element_id_stack.push(element_id.into());
        let result = f(self);
        self.element_id_stack.pop();
        result
    }

    /// Use a piece of state that exists as long this element is being rendered in consecutive frames.
    pub fn use_keyed_state<S: 'static>(
        &mut self,
        key: impl Into<ElementId>,
        cx: &mut App,
        init: impl FnOnce(&mut Self, &mut Context<S>) -> S,
    ) -> Entity<S> {
        let current_view = self.current_view();
        self.with_global_id(key.into(), |global_id, window| {
            window.with_element_state(global_id, |state: Option<Entity<S>>, window| {
                if let Some(state) = state {
                    (state.clone(), state)
                } else {
                    let new_state = cx.new(|cx| init(window, cx));
                    Self::observe_keyed_state(&new_state, current_view, cx);
                    (new_state.clone(), new_state)
                }
            })
        })
    }

    /// Use a piece of state that exists as long this element is being rendered in consecutive frames, without needing to specify a key
    ///
    /// NOTE: This method uses the location of the caller to generate an ID for this state.
    ///       If this is not sufficient to identify your state (e.g. you're rendering a list item),
    ///       you can provide a custom ElementID using the `use_keyed_state` method.
    #[track_caller]
    pub fn use_state<S: 'static>(
        &mut self,
        cx: &mut App,
        init: impl FnOnce(&mut Self, &mut Context<S>) -> S,
    ) -> Entity<S> {
        self.use_keyed_state(
            ElementId::CodeLocation(*core::panic::Location::caller()),
            cx,
            init,
        )
    }

    /// Updates or initializes state for an element with the given id that lives across multiple
    /// frames. If an element with this ID existed in the rendered frame, its state will be passed
    /// to the given closure. The state returned by the closure will be stored so it can be referenced
    /// when drawing the next frame. This method should only be called as part of element drawing.
    #[inline(always)]
    pub fn with_element_state<S, R>(
        &mut self,
        global_id: &GlobalElementId,
        f: impl FnOnce(Option<S>, &mut Self) -> (R, S),
    ) -> R
    where
        S: 'static,
    {
        self.invalidator.debug_assert_paint_or_prepaint();

        let (key, state) = self.take_element_state(global_id, TypeId::of::<S>());

        if let Some(any) = state {
            let ElementStateBox {
                inner,
                #[cfg(debug_assertions)]
                type_name,
            } = any;
            // Using the extra inner option to avoid needing to reallocate a new box.
            let mut state_box = inner
                .downcast::<Option<S>>()
                .map_err(|_| {
                    #[cfg(debug_assertions)]
                    {
                        anyhow::anyhow!(
                            "invalid element state type for id, requested {:?}, actual: {:?}",
                            std::any::type_name::<S>(),
                            type_name
                        )
                    }

                    #[cfg(not(debug_assertions))]
                    {
                        anyhow::anyhow!(
                            "invalid element state type for id, requested {:?}",
                            std::any::type_name::<S>(),
                        )
                    }
                })
                .unwrap();

            let state = state_box.take().expect(
                "reentrant call to with_element_state for the same state type and element id",
            );
            let (result, state) = f(Some(state), self);
            state_box.replace(state);
            self.insert_element_state(
                key,
                ElementStateBox {
                    inner: state_box,
                    #[cfg(debug_assertions)]
                    type_name,
                },
            );
            result
        } else {
            let (result, state) = f(None, self);
            self.insert_element_state(
                key,
                ElementStateBox {
                    inner: Box::new(Some(state)),
                    #[cfg(debug_assertions)]
                    type_name: std::any::type_name::<S>(),
                },
            );
            result
        }
    }

    /// A variant of `with_element_state` that allows the element's id to be optional. This is a convenience
    /// method for elements where the element id may or may not be assigned. Prefer using `with_element_state`
    /// when the element is guaranteed to have an id.
    ///
    /// The first option means 'no ID provided'
    /// The second option means 'not yet initialized'
    pub fn with_optional_element_state<S, R>(
        &mut self,
        global_id: Option<&GlobalElementId>,
        f: impl FnOnce(Option<Option<S>>, &mut Self) -> (R, Option<S>),
    ) -> R
    where
        S: 'static,
    {
        self.invalidator.debug_assert_paint_or_prepaint();

        if let Some(global_id) = global_id {
            self.with_element_state(global_id, |state, cx| {
                let (result, state) = f(Some(state), cx);
                let state =
                    state.expect("you must return some state when you pass some element id");
                (result, state)
            })
        } else {
            let (result, state) = f(None, self);
            debug_assert!(
                state.is_none(),
                "you must not return an element state when passing None for the global id"
            );
            result
        }
    }

    /// Executes the given closure within the context of a tab group.
    #[inline]
    pub fn with_tab_group<R>(&mut self, index: Option<isize>, f: impl FnOnce(&mut Self) -> R) -> R {
        if let Some(index) = index {
            self.next_frame.tab_stops.begin_group(index);
            let result = f(self);
            self.next_frame.tab_stops.end_group();
            result
        } else {
            f(self)
        }
    }

    /// Defers the drawing of the given element, scheduling it to be painted on top of the currently-drawn tree
    /// at a later time. The `priority` parameter determines the drawing order relative to other deferred elements,
    /// with higher values being drawn on top.
    ///
    /// When `content_mask` is provided, the deferred element will be clipped to that region during
    /// both prepaint and paint. When `None`, no additional clipping is applied.
    ///
    /// This method should only be called as part of the prepaint phase of element drawing.
    pub fn defer_draw(
        &mut self,
        element: AnyElement,
        absolute_offset: Point<Pixels>,
        priority: usize,
        content_mask: Option<ContentMask<Pixels>>,
    ) {
        self.defer_draw_with_stack_key(element, absolute_offset, priority, content_mask, None)
    }

    /// vue-native fork: [`Window::defer_draw`], sorted among draws of equal
    /// `priority` by `stack_key` (see [`crate::Deferred::with_stack_key`]).
    pub fn defer_draw_with_stack_key(
        &mut self,
        element: AnyElement,
        absolute_offset: Point<Pixels>,
        priority: usize,
        content_mask: Option<ContentMask<Pixels>>,
        stack_key: Option<Rc<[u128]>>,
    ) {
        self.invalidator.debug_assert_prepaint();
        let parent_node = self.next_frame.dispatch_tree.active_node_id().unwrap();
        self.next_frame.deferred_draws.push(DeferredDraw {
            current_view: self.current_view(),
            parent_node,
            element_id_stack: self.element_id_stack.clone(),
            text_style_stack: self.text_style_stack.clone(),
            content_mask,
            rem_size: self.rem_size(),
            priority,
            element: Some(element),
            absolute_offset,
            element_transform: self.element_transform,
            a11y_parent: self.a11y.is_active().then(|| self.a11y.nodes.current_id()),
            vn_stack: stack_key,
            element_opacity: self.element_opacity,
            vn_light_limit: self.vn_light_limit,
            vn_clip: if content_mask.is_some() {
                self.vn_clip_stack.clone()
            } else {
                crate::VnClipNode::color_filters(&self.vn_clip_stack)
            },
            vn_scope: self.vn_defer_scope.clone(),
            prepaint_range: PrepaintStateIndex::default()..PrepaintStateIndex::default(),
            paint_range: PaintIndex::default()..PaintIndex::default(),
            accessed_entities: FxHashSet::default(),
        });
    }

    /// Creates a new painting layer. A "layer" is a batch of geometry that are
    /// non-overlapping and have the same draw order. This is typically used
    /// for performance reasons.
    ///
    /// Layers painted inside `f` are drawn above this layer, including above
    /// what `f` paints after them.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_layer<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        self.invalidator.debug_assert_paint();

        self.next_frame.scene.push_layer();
        let result = f(self);
        self.next_frame.scene.pop_layer();
        result
    }

    /// Paint the drop (non-inset) shadows from `shadows` into the scene at the current
    /// z-index. Inset shadows are skipped; paint those with [`Self::paint_inset_shadows`]
    /// after the element's background so they layer on top of the fill.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    ///
    /// vue-native fork: a drop shadow is drawn outside the element's border box
    /// only, as CSS clips an outer `box-shadow` (CSS Backgrounds 3 §7.1). So a
    /// translucent background shows what is behind the element, not the
    /// shadow; a focus ring (`0 0 0 3px`) on a transparent control is a ring.
    pub fn paint_drop_shadows(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        shadows: &[BoxShadow],
    ) {
        self.paint_outer_shadows(
            bounds,
            corner_radii,
            Corners::default(),
            shadows,
            SHADOW_OUTSIDE_BOX,
        );
    }

    /// vue-native fork: [`Self::paint_drop_shadows`] without the cut-out: the
    /// shadow also fills the area under the border box. For a shadow that
    /// stands in for the element's own painting ([`Style::vn_shadow_under_box`]).
    pub fn paint_drop_shadows_under_box(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        shadows: &[BoxShadow],
    ) {
        self.paint_outer_shadows(
            bounds,
            corner_radii,
            Corners::default(),
            shadows,
            SHADOW_UNDER_BOX,
        );
    }

    /// vue-native fork: [`Self::paint_drop_shadows`] (or, with `under_box`,
    /// [`Self::paint_drop_shadows_under_box`]) for a box with CSS `corner-shape`.
    pub fn vn_paint_drop_shadows(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        corner_shapes: Corners<CornerShape>,
        shadows: &[BoxShadow],
        under_box: bool,
    ) {
        let kind = if under_box {
            SHADOW_UNDER_BOX
        } else {
            SHADOW_OUTSIDE_BOX
        };
        self.paint_outer_shadows(bounds, corner_radii, corner_shapes, shadows, kind);
    }

    fn paint_outer_shadows(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        corner_shapes: Corners<CornerShape>,
        shadows: &[BoxShadow],
        kind: u32,
    ) {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        let content_mask = self.snapped_content_mask();
        let opacity = self.element_opacity();
        let element_bounds = self.cover_bounds(bounds);
        let element_corner_radii = corner_radii.scale(scale_factor);
        for shadow in shadows {
            if shadow.inset {
                continue;
            }
            let shape_bounds =
                self.cover_bounds((bounds + shadow.offset).dilate(shadow.spread_radius));
            if shape_bounds.is_empty() {
                continue;
            }
            let blur_radius = shadow.blur_radius.scale(scale_factor);
            let spread = shadow.spread_radius;
            let shadow_radius = |r: Pixels| spread_shadow_radius(r, spread);
            let shadow_corner_radii = Corners {
                top_left: shadow_radius(corner_radii.top_left),
                top_right: shadow_radius(corner_radii.top_right),
                bottom_right: shadow_radius(corner_radii.bottom_right),
                bottom_left: shadow_radius(corner_radii.bottom_left),
            };
            self.next_frame.scene.insert_primitive(Shadow {
                order: 0,
                blur_radius,
                // Leave room for the tail of the blur.
                bounds: shape_bounds.dilate(blur_radius * 3.),
                content_mask,
                corner_radii: element_corner_radii,
                color: shadow.color.opacity(opacity),
                shape_bounds,
                shape_corner_radii: shadow_corner_radii.scale(scale_factor),
                inset: kind,
                pad: 0,
                transformation: self.element_transform,
                element_bounds,
                corner_shapes: CornerShapes::new(&corner_shapes),
            });
        }
    }

    /// Paint the inset shadows from `shadows` into the scene at the current z-index. Should
    /// be called after the element's background so the shadow layers on top of the fill.
    /// Drop shadows are skipped; paint those with [`Self::paint_drop_shadows`] before the background.
    pub fn paint_inset_shadows(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        shadows: &[BoxShadow],
    ) {
        self.vn_paint_inset_shadows(bounds, corner_radii, Corners::default(), shadows);
    }

    /// vue-native fork: [`Self::paint_inset_shadows`] for a box with CSS `corner-shape`. A
    /// shaped corner's hole is the inner edge of a border as wide as the spread (css-borders-4
    /// §3.9.4), not the corner shrunk by it.
    pub fn vn_paint_inset_shadows(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        corner_shapes: Corners<CornerShape>,
        shadows: &[BoxShadow],
    ) {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        let content_mask = self.snapped_content_mask();
        let opacity = self.element_opacity();
        let element_bounds = self.cover_bounds(bounds);
        let element_corner_radii = corner_radii.scale(scale_factor);
        for shadow in shadows {
            if !shadow.inset {
                continue;
            }
            let hole = (bounds + shadow.offset).dilate(-shadow.spread_radius);
            // Clamp at zero so a large spread can't produce negative radii, which would
            // break the SDF in the shader.
            let zero = Pixels::ZERO;
            let spread = shadow.spread_radius;
            let hole_radius = |radius: Pixels, shape: CornerShape| {
                if shape.is_round() || spread <= zero {
                    (radius - spread).max(zero)
                } else {
                    radius
                }
            };
            let hole_corner_radii = Corners {
                top_left: hole_radius(corner_radii.top_left, corner_shapes.top_left),
                top_right: hole_radius(corner_radii.top_right, corner_shapes.top_right),
                bottom_right: hole_radius(corner_radii.bottom_right, corner_shapes.bottom_right),
                bottom_left: hole_radius(corner_radii.bottom_left, corner_shapes.bottom_left),
            };
            let inset = f32::from(spread.max(zero)) * scale_factor;
            self.next_frame.scene.insert_primitive(Shadow {
                order: 0,
                blur_radius: shadow.blur_radius.scale(scale_factor),
                bounds: element_bounds,
                content_mask,
                corner_radii: element_corner_radii,
                color: shadow.color.opacity(opacity),
                shape_bounds: self.cover_bounds(hole),
                shape_corner_radii: hole_corner_radii.scale(scale_factor),
                inset: SHADOW_INSET,
                pad: 0,
                transformation: self.element_transform,
                element_bounds,
                corner_shapes: CornerShapes::new(&corner_shapes).with_insets(Corners {
                    top_left: (inset, inset),
                    top_right: (inset, inset),
                    bottom_right: (inset, inset),
                    bottom_left: (inset, inset),
                }),
            });
        }
    }

    fn largest_border_interior(quad: &Quad) -> Bounds<ScaledPixels> {
        let size = quad.bounds.size;
        let diagonal = (size.width.0 * size.width.0 + size.height.0 * size.height.0).sqrt();
        if diagonal == 0. {
            return Bounds::default();
        }
        // The interior's corners sit on the corner arcs. Taking the angle along
        // the arc whose tangent is the quad's aspect ratio stays within 1% of
        // the largest interior.
        let cos = size.height.0 / diagonal;
        let sin = size.width.0 / diagonal;

        // A corner's inner border edge is a quarter ellipse around the
        // corner's center, with the border widths taken off its radius.
        let corner_inset = |radius: ScaledPixels, width_x: ScaledPixels, width_y: ScaledPixels| {
            point(
                width_x.max(radius - (radius - width_x) * cos),
                width_y.max(radius - (radius - width_y) * sin),
            )
        };

        let radii = &quad.corner_radii;
        let widths = &quad.border_widths;
        let top_left = corner_inset(radii.top_left, widths.left, widths.top);
        let top_right = corner_inset(radii.top_right, widths.right, widths.top);
        let bottom_right = corner_inset(radii.bottom_right, widths.right, widths.bottom);
        let bottom_left = corner_inset(radii.bottom_left, widths.left, widths.bottom);

        // vue-native fork: whole device pixels, so the strips meet on pixel edges wherever the
        // quad is; a fractional seam's coverage drifts with the float noise of the position.
        let inset = |a: ScaledPixels, b: ScaledPixels| ScaledPixels((a.max(b).0 + 1.0).ceil());
        Bounds::from_corners(
            quad.bounds.origin
                + point(
                    inset(top_left.x, bottom_left.x),
                    inset(top_left.y, top_right.y),
                ),
            quad.bounds.bottom_right()
                - point(
                    inset(top_right.x, bottom_right.x),
                    inset(bottom_left.y, bottom_right.y),
                ),
        )
    }

    /// Paint one or more quads into the scene for the next frame at the current stacking context.
    /// Quads are colored rectangular regions with an optional background, border, and corner radius.
    /// see [`fill`], [`outline`], and [`quad`] to construct this type.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    ///
    /// Note that the `quad.corner_radii` are allowed to exceed the bounds, creating sharp corners
    /// where the circular arcs meet. This will not display well when combined with dashed borders.
    /// Use `Corners::clamp_radii_for_quad_size` if the radii should fit within the bounds.
    pub fn paint_quad(&mut self, quad: PaintQuad) {
        self.invalidator.debug_assert_paint();

        let opacity = self.element_opacity();
        let snapped_bounds = self.snap_bounds(quad.bounds);
        let snapped_border_widths = self.snap_border_widths(quad.border_widths);
        let quad = Quad {
            order: 0,
            bounds: snapped_bounds,
            content_mask: self.snapped_content_mask(),
            background: quad.background.opacity(opacity),
            border_color: quad.border_color.opacity(opacity),
            corner_radii: quad.corner_radii.scale(self.scale_factor()),
            border_widths: snapped_border_widths,
            border_style: quad.border_style,
            transformation: self.element_transform,
            corner_shapes: CornerShapes::new(&quad.corner_shapes),
        };
        self.insert_quad(quad);
    }

    fn insert_quad(&mut self, quad: Quad) {
        let has_background = !quad.background.is_transparent();
        let has_border =
            quad.border_widths != Edges::default() && !quad.border_color.is_transparent();
        if !has_background && !has_border {
            return;
        }

        let is_rectangle =
            quad.border_widths == Edges::default() && quad.corner_radii == Corners::default();
        if has_background && is_rectangle {
            self.next_frame.scene.insert_primitive(quad);
            return;
        }

        // The strip split below carves the quad into AXIS-ALIGNED pieces and
        // clips each with an axis-aligned content mask. Under a rotation those
        // masks no longer correspond to the pieces they are clipping, so the
        // optimisation is skipped rather than made wrong. (vue-native fork:
        // under a rounded content mask too: a strip's mask would cut through
        // the curve, and `ContentMask::intersect` squares such a corner.)
        // A shaped corner reaches past the rounded interior the split assumes.
        if !quad.transformation.is_unit()
            || quad.content_mask.is_rounded()
            || !quad.corner_shapes.is_round()
        {
            self.next_frame.scene.insert_primitive(quad);
            return;
        }

        let plain_border = quad.corner_radii == Corners::default()
            && quad.border_style == BorderStyle::Solid
            && (!has_background || quad.border_color.is_opaque());

        // Splitting off the interior leaves only the strips around it for the
        // border and corner shading.
        let outer_bounds = quad.bounds;
        let inner_bounds = if plain_border {
            quad.bounds.extend(quad.border_widths.map(|width| -*width))
        } else {
            Self::largest_border_interior(&quad)
        };

        // A plain border's strips can be plain rectangles of the border color.
        // Otherwise, each strip is the whole quad masked to the strip, so the
        // border, corners and gradients are still shaded relative to the full quad.
        let strip_quad = if plain_border {
            Quad {
                background: quad.border_color.into(),
                border_widths: Edges::default(),
                ..quad
            }
        } else {
            quad
        };

        if inner_bounds.is_empty() {
            self.next_frame.scene.insert_primitive(strip_quad);
            return;
        }

        // vue-native fork: a ring background paints nothing inside the border.
        if has_background && !quad.background.is_ring() {
            self.next_frame.scene.insert_primitive(Quad {
                content_mask: ContentMask::rect(quad.content_mask.bounds.intersect(&inner_bounds)),
                border_widths: Edges::default(),
                corner_radii: Corners::default(),
                ..quad
            });
        }

        let strips = [
            // Top
            Bounds::from_corners(
                outer_bounds.origin,
                point(outer_bounds.right(), inner_bounds.top()),
            ),
            // Bottom
            Bounds::from_corners(
                point(outer_bounds.left(), inner_bounds.bottom()),
                outer_bounds.bottom_right(),
            ),
            // Left
            Bounds::from_corners(
                point(outer_bounds.left(), inner_bounds.top()),
                inner_bounds.bottom_left(),
            ),
            // Right
            Bounds::from_corners(
                inner_bounds.top_right(),
                point(outer_bounds.right(), inner_bounds.bottom()),
            ),
        ];

        for strip in strips {
            self.next_frame.scene.insert_primitive(Quad {
                content_mask: ContentMask::rect(quad.content_mask.bounds.intersect(&strip)),
                ..strip_quad
            });
        }
    }

    /// Paint a backdrop blur rectangle into the scene at the current z-index.
    ///
    /// This is the primitive behind CSS `backdrop-filter: blur()`: the pixels
    /// already painted behind `bounds` are replaced with a blurred copy of
    /// themselves, clipped to the rounded rect described by `corner_radii`.
    ///
    /// The blur samples the render target as it exists at its paint position,
    /// so renderers may need to break the current pass when this primitive is
    /// encountered. Prefer one blur rect per glass surface rather than many
    /// small ones. Renderers without backdrop blur support ignore this
    /// primitive entirely, including its tint.
    ///
    /// This method should only be called as part of the paint phase of element
    /// drawing.
    pub fn paint_backdrop_blur_rect(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        effect: BackdropBlurEffect,
    ) {
        self.vn_paint_backdrop_blur_rect(bounds, corner_radii, Corners::default(), effect);
    }

    /// vue-native fork: [`Self::paint_backdrop_blur_rect`] with CSS `corner-shape`.
    pub fn vn_paint_backdrop_blur_rect(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        corner_shapes: Corners<CornerShape>,
        effect: BackdropBlurEffect,
    ) {
        self.invalidator.debug_assert_paint();

        let opacity = self.element_opacity();
        if opacity <= 0. {
            return;
        }

        let scale_factor = self.scale_factor();
        let blur_radius = effect.radius.scale(scale_factor);
        if blur_radius.0 <= 0. {
            let tint = effect.tint.opacity(opacity);
            if tint.a > 0. {
                self.paint_quad(
                    fill(bounds, tint)
                        .corner_radii(corner_radii)
                        .corner_shapes(corner_shapes),
                );
            }
            return;
        }

        // vue-native fork: the blur has no `transformation` of its own, so the
        // element transform is folded into its rect — without this a popper
        // positioned by `transform: translate()` blurred a ghost at its
        // untransformed place. Under a rotation there is no rect to fold it
        // into, and nothing is drawn rather than the ghost.
        let Some((bounds, k)) =
            crate::scene::axis_aligned_through(self.snap_bounds(bounds), self.element_transform)
        else {
            return;
        };
        self.next_frame.scene.insert_primitive(BackdropBlurRect {
            order: 0,
            pad: 0,
            bounds,
            content_mask: self.snapped_content_mask(),
            corner_radii: corner_radii.scale(scale_factor * k),
            blur_radius,
            opacity,
            tint: effect.tint,
            corner_shapes: CornerShapes::new(&corner_shapes),
        });
    }

    /// Paint a custom-shaded rounded rect into the scene at the current
    /// z-index — the primitive behind the `--shading` CSS property.
    ///
    /// `spec.id` selects one of the built-in fragment pipelines and `params`
    /// are its positional arguments. Parameters the schema marks as lengths
    /// arrive in LOGICAL pixels and are scaled here, exactly like every other
    /// length in a primitive.
    ///
    /// An effect that reads the backdrop ([`EFFECT_FLAG_NEEDS_BACKDROP`])
    /// samples the render target as it exists at its paint position, so — like
    /// [`Self::paint_backdrop_blur_rect`] — renderers break the current pass
    /// when they meet one, and the scene forces everything painted afterwards
    /// to draw above it. An effect that does not is an ordinary blended quad
    /// and costs nothing extra.
    ///
    /// Renderers without effect support (or on hardware below D3D feature
    /// level 11) ignore this primitive entirely.
    ///
    /// This method should only be called as part of the paint phase of element
    /// drawing.
    pub fn paint_effect_quad(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        spec: EffectSpec,
    ) {
        self.vn_paint_effect(bounds, corner_radii, spec, 0);
    }

    /// vue-native fork: [`Self::paint_effect_quad`] for `element`
    /// ([`Self::vn_take_effect_element`]), which keys an `[SkHistory]` state.
    pub fn vn_paint_effect(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        spec: EffectSpec,
        element: u64,
    ) {
        self.vn_paint_effect_with(
            bounds,
            corner_radii,
            Corners::default(),
            spec,
            element,
            None,
        );
    }

    /// vue-native: [`Self::vn_paint_effect`] with the images `spec` samples,
    /// resolved through [`crate::set_effect_texture_resolver`].
    pub fn vn_paint_textured_effect(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        corner_shapes: Corners<CornerShape>,
        spec: EffectSpec,
        element: u64,
        cx: &mut App,
    ) {
        let textures = crate::resolve_effect_textures(&spec, self, cx);
        self.vn_paint_effect_with(bounds, corner_radii, corner_shapes, spec, element, textures);
    }

    fn vn_paint_effect_with(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        corner_shapes: Corners<CornerShape>,
        spec: EffectSpec,
        element: u64,
        textures: Option<Arc<crate::EffectTextureSet>>,
    ) {
        self.invalidator.debug_assert_paint();
        let opacity = self.element_opacity();
        let Some(mut quad) = self.vn_effect_quad(
            bounds,
            corner_radii,
            corner_shapes,
            spec,
            element,
            opacity,
            textures.as_deref(),
        ) else {
            return;
        };
        quad.flags &= !crate::EFFECT_FLAG_NEEDS_CONTENT;
        let history = vn_history_key(element, &spec);
        if history == 0 {
            quad.flags &= !crate::EFFECT_FLAG_HISTORY;
            self.next_frame
                .scene
                .insert_primitive(crate::Primitive::EffectQuad(quad, textures));
            return;
        }
        let content_mask = quad.content_mask;
        self.next_frame.scene.vn_push_effect(crate::VnEffectPaint {
            draws: vec![crate::VnEffectDraw {
                quad,
                history,
                textures,
            }],
            content: false,
            content_mask,
        });
        self.next_frame.scene.vn_pop_isolation();
    }

    /// vue-native fork: names the element whose style paints next
    /// ([`Self::vn_take_effect_element`]).
    pub fn vn_set_effect_element(&mut self, id: Option<&GlobalElementId>) {
        self.vn_effect_element = vn_element_key(id);
    }

    /// vue-native fork: the element [`Self::vn_set_effect_element`] named, 0
    /// for none; taken, so a child without an identity does not inherit it.
    pub fn vn_take_effect_element(&mut self) -> u64 {
        mem::take(&mut self.vn_effect_element)
    }

    /// vue-native fork: paints `f` into an isolated group at full opacity, which
    /// the `[SkContent]` effects among `effects` composite in its place; the
    /// opacity share none of them takes composites the group as it is.
    #[allow(clippy::too_many_arguments)]
    pub fn vn_with_effect_content<R>(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        corner_shapes: Corners<CornerShape>,
        effects: &[(EffectSpec, f32, Option<Arc<crate::EffectTextureSet>>)],
        element: u64,
        cx: &mut App,
        f: impl FnOnce(&mut Self, &mut App) -> R,
    ) -> R {
        let opacity = self.element_opacity();
        if !self.invalidator.is_painting() || opacity <= 0. {
            return f(self, cx);
        }
        let mut draws = Vec::new();
        let mut plain = 1.;
        for (spec, weight, textures) in effects {
            if spec.flags & crate::EFFECT_FLAG_NEEDS_CONTENT == 0 || *weight <= 0. {
                continue;
            }
            let Some(mut quad) = self.vn_effect_quad(
                bounds,
                corner_radii,
                corner_shapes,
                *spec,
                element,
                opacity * weight,
                textures.as_deref(),
            ) else {
                continue;
            };
            let history = vn_history_key(element, spec);
            if history == 0 {
                quad.flags &= !crate::EFFECT_FLAG_HISTORY;
            }
            plain -= weight;
            draws.push(crate::VnEffectDraw {
                quad,
                history,
                textures: textures.clone(),
            });
        }
        let content_mask = self.snapped_content_mask();
        if plain > 1e-3 {
            draws.insert(
                0,
                crate::VnEffectDraw {
                    quad: EffectQuad {
                        effect_id: crate::effect_id::CONTENT,
                        bounds: content_mask.bounds,
                        content_mask,
                        opacity: opacity * plain.min(1.),
                        scale: self.scale_factor(),
                        flags: crate::EFFECT_FLAG_NEEDS_CONTENT,
                        ..Default::default()
                    },
                    history: 0,
                    textures: None,
                },
            );
        }
        self.next_frame.scene.vn_push_effect(crate::VnEffectPaint {
            draws,
            content: true,
            content_mask,
        });
        let outer = mem::replace(&mut self.element_opacity, 1.);
        let group = self.vn_group_opacity;
        self.vn_group_opacity = group * opacity;
        let result = f(self, cx);
        self.vn_paint_scope(element, opacity, cx);
        self.vn_group_opacity = group;
        self.element_opacity = outer;
        self.next_frame.scene.vn_pop_isolation();
        result
    }

    /// The quad `spec` draws over `bounds` at `opacity`, None when it draws
    /// nothing; asks for the next frame while it animates.
    #[allow(clippy::too_many_arguments)]
    fn vn_effect_quad(
        &mut self,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        corner_shapes: Corners<CornerShape>,
        spec: EffectSpec,
        element: u64,
        opacity: f32,
        textures: Option<&crate::EffectTextureSet>,
    ) -> Option<EffectQuad> {
        if !spec.is_some() || opacity <= 0. {
            return None;
        }

        let scale_factor = self.scale_factor();
        let bleed = px(spec.bleed());
        // An outer glow needs somewhere to land, so the drawn quad is the
        // border box dilated by `bleed` — with the corner radii dilated to
        // match, which keeps the dilated shape a true Minkowski offset and
        // therefore keeps the SDF relationship the shader relies on exact.
        let draw_bounds = bounds.dilate(bleed);
        let draw_radii = Corners {
            top_left: corner_radii.top_left + bleed,
            top_right: corner_radii.top_right + bleed,
            bottom_right: corner_radii.bottom_right + bleed,
            bottom_left: corner_radii.bottom_left + bleed,
        };

        let mut params = spec.params;
        for (index, param) in params.iter_mut().enumerate() {
            if spec.length_mask & (1 << index) != 0 {
                *param *= scale_factor;
            }
        }
        crate::write_effect_texture_sizes(&spec, textures, &mut params);

        // vue-native fork: as for the backdrop blur — no `transformation`
        // field, so the element transform is folded into the rect, and a
        // rotated effect is not drawn rather than drawn unrotated elsewhere.
        let Some((draw_bounds, k)) = crate::scene::axis_aligned_through(
            self.snap_bounds(draw_bounds),
            self.element_transform,
        ) else {
            return None;
        };
        let bleed = bleed.scale(scale_factor);
        let elapsed = crate::scene::effect_clock_elapsed();
        let real_time = elapsed.as_secs_f32();
        let mut flags = spec.flags;
        let mut tier = 0;
        if let Some(param) = spec
            .quality_param
            .and_then(|slot| params.get_mut(usize::from(slot)))
        {
            if draw_bounds
                .intersect(&self.snapped_content_mask().bounds)
                .is_empty()
            {
                return None;
            }
            if spec.quality == crate::EffectQuality::Auto {
                flags |= crate::EFFECT_FLAG_AUTO_QUALITY;
            }
            tier = spec.quality.tier();
            *param = f32::from(tier);
        }
        // Quantize the shader clock even when another animation repaints the window faster.
        // Keep the deadline in f64 even once long uptime reduces GPU clock precision.
        let hz = match tier {
            1 => Some(30.),
            2 => Some(15.),
            _ => None,
        };
        let tick = hz.map(|hz| {
            let seconds = elapsed.as_secs_f64();
            let index = (seconds * hz).floor();
            let remaining = ((index + 1.) / hz - seconds).max(0.);
            ((index / hz) as f32, Duration::from_secs_f64(remaining))
        });
        let now = tick.map_or(real_time, |(time, _)| time);

        if let Some(slot) = spec.pointer_param.map(usize::from)
            && slot + 2 <= params.len()
        {
            // The element box as the shader recovers it from the drawn quad.
            let origin = draw_bounds.origin.map(|c| c.0 + bleed.0);
            let size = draw_bounds.size.map(|c| (c.0 - 2. * bleed.0).max(1.));
            let pointer = self.mouse_position.map(|c| c.0 * scale_factor);
            params[slot] = (pointer.x - origin.x) / size.width;
            params[slot + 1] = (pointer.y - origin.y) / size.height;
        }
        if let Some(slot) = spec.pointer_times_param.map(usize::from)
            && slot + 3 <= params.len()
        {
            let times = &self.vn_effect_pointer;
            params[slot..slot + 3].copy_from_slice(&[times.moved, times.entered, times.left]);
        }
        if spec.follows_pointer() {
            let view = self.current_view();
            self.vn_effect_pointer.views.insert(view);
        }
        if let Some(slot) = spec.animated_param.map(usize::from)
            && slot < params.len()
            && element != 0
        {
            let key = vn_phase_key(element, &spec);
            let previous = self.vn_effect_phases.get(&key).copied();
            let phase = VnEffectPhase::advance(previous, params[slot], now);
            self.vn_effect_phases.insert(key, phase);
            if let Some(speed) = phase.speed(now) {
                params[slot] = speed;
            }
        }

        let backdrop_reach = spec
            .backdrop_reach()
            .map(|reach| px(reach).scale(scale_factor));
        if backdrop_reach.is_some() {
            flags |= crate::EFFECT_FLAG_BACKDROP_REACH;
        }

        let mut clocked = spec;
        clocked.params = params;
        if spec.animated || clocked.clock_running(real_time) {
            if let Some((_, delay)) = tick {
                let due = Instant::now() + delay;
                let view = self.current_view();
                self.vn_effect_ticks
                    .entry(view)
                    .and_modify(|d| *d = (*d).min(due))
                    .or_insert(due);
            } else {
                self.request_animation_frame();
            }
        }

        Some(EffectQuad {
            order: 0,
            effect_id: spec.id,
            bounds: draw_bounds,
            content_mask: self.snapped_content_mask(),
            corner_radii: draw_radii.scale(scale_factor * k),
            params,
            opacity,
            time: now,
            bleed,
            backdrop_blur_radius: px(spec.backdrop_blur_radius()).scale(scale_factor),
            scale: scale_factor,
            flags,
            corner_shapes: CornerShapes::new(&corner_shapes),
            backdrop_reach: backdrop_reach.unwrap_or_default(),
            pad: 0,
        })
    }

    /// vue-native: makes `bounds` (rounded by `corner_radii`) transparent in
    /// this window's surface, erasing what was painted there so far; what is
    /// painted after it draws over the hole as usual. The window has to
    /// present with alpha for anything to show through (on Windows,
    /// DirectComposition: `Window::vn_composition_underlay`).
    ///
    /// This method should only be called as part of the paint phase of element
    /// drawing.
    pub fn vn_paint_punch(&mut self, bounds: Bounds<Pixels>, corner_radii: Corners<Pixels>) {
        self.invalidator.debug_assert_paint();
        let opacity = self.element_opacity();
        if opacity <= 0. {
            return;
        }
        let scale_factor = self.scale_factor();
        // No `transformation` field, as for the effects: a rotated box is not
        // punched rather than punched somewhere else.
        let Some((draw_bounds, k)) =
            crate::scene::axis_aligned_through(self.snap_bounds(bounds), self.element_transform)
        else {
            return;
        };
        self.next_frame.scene.insert_primitive(EffectQuad {
            order: 0,
            effect_id: crate::effect_id::PUNCH,
            bounds: draw_bounds,
            content_mask: self.snapped_content_mask(),
            corner_radii: corner_radii.scale(scale_factor * k),
            params: [0.; crate::EFFECT_PARAM_SLOTS],
            opacity,
            time: 0.,
            bleed: ScaledPixels(0.),
            backdrop_blur_radius: ScaledPixels(0.),
            scale: scale_factor,
            flags: 0,
            corner_shapes: CornerShapes::default(),
            backdrop_reach: ScaledPixels(0.),
            pad: 0,
        });
    }

    /// Paint the given `Path` into the scene for the next frame at the current z-index.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_path(&mut self, path: Path, color: impl Into<Background>) {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        let content_mask = self.content_mask();
        let opacity = self.element_opacity();
        let color: Background = color.into();
        // vue-native fork: every other primitive carries `element_transform`;
        // a path painted under one (a `<select>`'s chevron in a dialog centred
        // with `translate(-50%, -50%)`) stayed at its layout position, and was
        // culled against a content mask that is already in window space.
        let path = if self.element_transform.is_unit() {
            path
        } else {
            path.transformed(self.element_transform, scale_factor)
        };
        self.next_frame.scene.insert_primitive(PaintedPath::new(
            path,
            scale_factor,
            content_mask,
            color.opacity(opacity),
        ));
    }

    /// Paint an underline into the scene for the next frame at the current z-index.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_underline(
        &mut self,
        origin: Point<Pixels>,
        width: Pixels,
        style: &UnderlineStyle,
    ) {
        self.invalidator.debug_assert_paint();
        // vue-native fork: `Self::underline` carries `element_transform`.
        let underline = self.underline(origin, width, style);
        self.next_frame.scene.insert_primitive(underline);
    }

    /// Paint a strikethrough into the scene for the next frame at the current z-index.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_strikethrough(
        &mut self,
        origin: Point<Pixels>,
        width: Pixels,
        style: &StrikethroughStyle,
    ) {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        let height = style.thickness;
        let bounds = Bounds {
            origin: origin.map(|c| ScaledPixels(round_to_device_pixel(c.0, scale_factor))),
            size: size(self.snap_stroke(width), self.snap_stroke(height)),
        };
        let opacity = self.element_opacity();

        self.next_frame.scene.insert_primitive(Underline {
            order: 0,
            pad: 0,
            bounds,
            content_mask: self.snapped_content_mask(),
            thickness: self.snap_stroke(style.thickness),
            color: style.color.unwrap_or_default().opacity(opacity),
            wavy: false.into(),
            transformation: self.element_transform,
        });
    }

    /// Paints a monochrome (non-emoji) glyph into the scene for the next frame at the current z-index.
    ///
    /// The y component of the origin is the baseline of the glyph.
    /// You should generally prefer to use the [`ShapedLine::paint`](crate::ShapedLine::paint) or
    /// [`WrappedLine::paint`](crate::WrappedLine::paint) methods in the [`TextSystem`](crate::TextSystem).
    /// This method is only useful if you need to paint a single glyph that has already been shaped.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_glyph(
        &mut self,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
        color: Hsla,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();

        let element_opacity = self.element_opacity();
        let (glyph_origin, shift, transformation, scale_factor) = self.text_glyph_placement(origin);
        let (integer_origin, subpixel_variant) = crate::text_system::quantize_shifted_glyph_origin(
            glyph_origin,
            shift,
            font_size.0 * scale_factor,
        );
        let subpixel_rendering = self.should_use_subpixel_rendering(font_id, font_size);
        let dilation = self.glyph_dilation(color);
        let params = RenderGlyphParams {
            font_id,
            glyph_id,
            font_size,
            subpixel_variant,
            scale_factor,
            is_emoji: false,
            subpixel_rendering,
            dilation,
        };

        let raster_bounds = self.text_system().raster_bounds(&params)?;
        if !raster_bounds.is_zero() {
            let tile = self
                .sprite_atlas
                .get_or_insert_with(params.clone().into(), &mut || {
                    let (size, bytes) = self.text_system().rasterize_glyph(&params)?;
                    Ok(Some((size, Cow::Owned(bytes))))
                })?
                .expect("Callback above only errors or returns Some");
            let bounds = Bounds {
                origin: integer_origin + raster_bounds.origin.map(Into::into),
                size: tile.bounds.size.map(Into::into),
            };
            let content_mask = self.snapped_content_mask();
            // The renderers read the sprite's spare word as its `font-dilation`.
            let contrast = match self
                .text_style_stack
                .iter()
                .rev()
                .find_map(|style| style.text_contrast)
            {
                Some(crate::TextContrast::Luminance) => 1,
                _ => 0,
            };

            if subpixel_rendering {
                self.next_frame.scene.insert_primitive(SubpixelSprite {
                    order: 0,
                    pad: contrast,
                    bounds,
                    content_mask,
                    color: color.opacity(element_opacity),
                    tile,
                    transformation,
                });
            } else {
                let raw_coverage = self.text_system().linear_glyph_coverage();
                self.next_frame.scene.insert_primitive(MonochromeSprite {
                    order: 0,
                    raw_coverage: raw_coverage.into(),
                    animation: SpriteAnimationId::NONE,
                    pad: contrast,
                    bounds,
                    content_mask,
                    color: color.opacity(element_opacity),
                    tile,
                    transformation,
                });
            }
        }
        Ok(())
    }

    /// vue-native fork: a glyph's origin in device pixels, the shift its run moves by, and the
    /// transform left to draw it with. A transform that only translates becomes the shift, so the
    /// glyph is rasterized at a subpixel position like untransformed text rather than resampled.
    fn glyph_placement(
        &self,
        origin: Point<Pixels>,
    ) -> (Point<ScaledPixels>, Point<f32>, TransformationMatrix) {
        let origin = origin.scale(self.scale_factor());
        let transform = self.element_transform;
        if transform.rotation_scale != TransformationMatrix::unit().rotation_scale {
            return (origin, Point::default(), transform);
        }
        let [x, y] = transform.translation;
        (origin, point(x, y), TransformationMatrix::unit())
    }

    /// vue-native fork: an emoji's whole-pixel origin, its run's shift rounded once.
    fn whole_pixel_origin(origin: Point<ScaledPixels>, shift: Point<f32>) -> Point<ScaledPixels> {
        point(
            ScaledPixels(round_half_toward_zero(origin.x.0) + round_half_toward_zero(shift.x)),
            ScaledPixels(round_half_toward_zero(origin.y.0) + round_half_toward_zero(shift.y)),
        )
    }

    /// vue-native fork: once text painted under a moving transform has held still for
    /// 200 ms, one frame repaints everything, cached views included, so
    /// it is rasterized at its device size. One timer, and none while nothing waits to settle.
    fn vn_arm_text_settle(&mut self, cx: &mut App) {
        if !self.vn_text_settle.arm_timer() {
            return;
        }
        self.vn_text_settle_timer = Some(self.spawn(cx, async move |cx| {
            loop {
                let wait = cx
                    .update(|window, _| window.vn_text_settle.remaining(std::time::Instant::now()));
                match wait {
                    Ok(Some(wait)) if !wait.is_zero() => {
                        cx.background_executor.timer(wait).await;
                    }
                    Ok(Some(_)) => {
                        cx.update(|window, _| {
                            window.vn_text_settle.begin_settle_frame();
                            window.refresh();
                        })
                        .ok();
                        return;
                    }
                    _ => {
                        cx.update(|window, _| window.vn_text_settle.disarm()).ok();
                        return;
                    }
                }
            }
        }));
    }

    /// vue-native fork: [`Self::glyph_placement`] for transformed text that may have settled,
    /// with the scale factor to rasterize at.
    fn text_glyph_placement(
        &mut self,
        origin: Point<Pixels>,
    ) -> (Point<ScaledPixels>, Point<f32>, TransformationMatrix, f32) {
        use crate::text_system::GlyphTransform;
        let scale_factor = self.scale_factor();
        let transform = self.element_transform;
        let rigid = self
            .text_style_stack
            .iter()
            .any(|style| style.will_change_transform == Some(true));
        match self.vn_text_settle.placement(&transform, rigid) {
            GlyphTransform::Default => {
                let (origin, shift, transform) = self.glyph_placement(origin);
                (origin, shift, transform, scale_factor)
            }
            GlyphTransform::Pending => (
                origin.scale(scale_factor),
                Point::default(),
                transform,
                scale_factor,
            ),
            GlyphTransform::Fold { scale } => {
                let origin = origin.scale(scale_factor);
                let [x, y] = transform.translation;
                (
                    point(
                        ScaledPixels(origin.x.0 * scale + x),
                        ScaledPixels(origin.y.0 * scale + y),
                    ),
                    Point::default(),
                    TransformationMatrix::unit(),
                    scale_factor * scale,
                )
            }
        }
    }

    /// vue-native fork: paints a glyph's CSS `text-shadow`, its coverage in `color` blurred by
    /// `blur_radius`. `origin` is the shadow's baseline origin, offset included.
    pub fn paint_glyph_shadow(
        &mut self,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
        is_emoji: bool,
        color: Hsla,
        blur_radius: Pixels,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();
        if blur_radius <= px(0.) && !is_emoji {
            return self.paint_glyph(origin, font_id, glyph_id, font_size, color);
        }

        let (glyph_origin, shift, transformation, scale_factor) = self.text_glyph_placement(origin);
        let (integer_origin, subpixel_variant) = if is_emoji {
            (
                Self::whole_pixel_origin(glyph_origin, shift),
                Point::default(),
            )
        } else {
            crate::text_system::quantize_shifted_glyph_origin(
                glyph_origin,
                shift,
                font_size.0 * scale_factor,
            )
        };
        let glyph = RenderGlyphParams {
            font_id,
            glyph_id,
            font_size,
            subpixel_variant,
            scale_factor,
            is_emoji,
            subpixel_rendering: false,
            dilation: if is_emoji {
                0
            } else {
                self.glyph_dilation(color)
            },
        };
        let raster_bounds = self.text_system().raster_bounds(&glyph)?;
        if raster_bounds.is_zero() {
            return Ok(());
        }
        let params = GlyphShadowParams {
            sigma_quarters: GlyphShadowParams::quantize_sigma(blur_radius.0 / 2. * scale_factor),
            glyph,
        };
        let padding = params.padding();
        let sigma = params.sigma();
        let Some(tile) = self.sprite_atlas.get_or_insert_with(
            AtlasKey::GlyphShadow(params.clone()),
            &mut || {
                let (size, coverage) = self.text_system().rasterize_glyph(&params.glyph)?;
                let (size, blurred) = blur_glyph_coverage(size, &coverage, sigma);
                Ok(Some((size, Cow::Owned(blurred))))
            },
        )?
        else {
            return Ok(());
        };
        let bounds = Bounds {
            origin: integer_origin + raster_bounds.origin.map(Into::into)
                - point(ScaledPixels(padding as f32), ScaledPixels(padding as f32)),
            size: tile.bounds.size.map(Into::into),
        };
        let content_mask = self.snapped_content_mask();
        self.next_frame.scene.insert_primitive(MonochromeSprite {
            order: 0,
            raw_coverage: true.into(),
            animation: SpriteAnimationId::NONE,
            pad: 0,
            bounds,
            content_mask,
            color: color.opacity(self.element_opacity()),
            tile,
            transformation,
        });
        Ok(())
    }

    /// vue-native fork: the platform's dilation level for a glyph in `color`. Under
    /// `font-smoothing: antialiased` none, as WebKit draws it on macOS.
    fn glyph_dilation(&self, color: Hsla) -> u8 {
        let smoothing = self
            .text_style_stack
            .iter()
            .rev()
            .find_map(|style| style.font_smoothing);
        if smoothing == Some(crate::FontSmoothing::Antialiased) {
            return 0;
        }
        self.text_system().glyph_dilation_for_color(color)
    }

    fn should_use_subpixel_rendering(&self, font_id: FontId, font_size: Pixels) -> bool {
        // Checked first because it's cheap, while some platforms lock the window to read its
        // background appearance, and this runs for every glyph.
        if !self.platform_window.is_subpixel_rendering_supported()
            || self.text_system().linear_glyph_coverage()
        {
            return false;
        }
        // vue-native fork: an isolated layer starts transparent, and
        // subpixel text has no alpha of its own to composite it with
        // (Chromium too draws grayscale text into a layer that is not opaque).
        if self.next_frame.scene.vn_is_isolating() {
            return false;
        }

        let smoothing = self
            .text_style_stack
            .iter()
            .rev()
            .find_map(|style| style.font_smoothing)
            .unwrap_or_default();
        match smoothing {
            crate::FontSmoothing::Antialiased => return false,
            // Right over opaque content; over a see-through backdrop the subpixel coverage
            // shows as colour fringes.
            crate::FontSmoothing::SubpixelAntialiased => {}
            crate::FontSmoothing::Auto => {
                if self.platform_window.background_appearance()
                    != WindowBackgroundAppearance::Opaque
                {
                    return false;
                }
            }
        }

        let mode = match self.text_rendering_mode.get() {
            TextRenderingMode::PlatformDefault => self
                .text_system()
                .recommended_rendering_mode(font_id, font_size),
            mode => mode,
        };

        mode == TextRenderingMode::Subpixel
    }

    /// Paints an emoji glyph into the scene for the next frame at the current z-index.
    ///
    /// The y component of the origin is the baseline of the glyph.
    /// You should generally prefer to use the [`ShapedLine::paint`](crate::ShapedLine::paint) or
    /// [`WrappedLine::paint`](crate::WrappedLine::paint) methods in the [`TextSystem`](crate::TextSystem).
    /// This method is only useful if you need to paint a single emoji that has already been shaped.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_emoji(
        &mut self,
        origin: Point<Pixels>,
        font_id: FontId,
        glyph_id: GlyphId,
        font_size: Pixels,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();

        let scale_factor = self.scale_factor();
        let (glyph_origin, shift, transformation) = self.glyph_placement(origin);
        let integer_origin = Self::whole_pixel_origin(glyph_origin, shift);
        let params = RenderGlyphParams {
            font_id,
            glyph_id,
            font_size,
            subpixel_variant: Default::default(),
            scale_factor,
            is_emoji: true,
            subpixel_rendering: false,
            dilation: 0,
        };

        let raster_bounds = self.text_system().raster_bounds(&params)?;
        if !raster_bounds.is_zero() {
            let tile = self
                .sprite_atlas
                .get_or_insert_with(params.clone().into(), &mut || {
                    let (size, bytes) = self.text_system().rasterize_glyph(&params)?;
                    Ok(Some((size, Cow::Owned(bytes))))
                })?
                .expect("Callback above only errors or returns Some");

            let bounds = Bounds {
                origin: integer_origin + raster_bounds.origin.map(Into::into),
                size: tile.bounds.size.map(Into::into),
            };
            let content_mask = self.snapped_content_mask();
            let opacity = self.element_opacity();

            self.next_frame.scene.insert_primitive(PolychromeSprite {
                order: 0,
                pad: 0,
                grayscale: false.into(),
                bounds,
                corner_radii: Default::default(),
                content_mask,
                tile,
                opacity,
                transformation,
                tint: Hsla::transparent_black(),
                corner_shapes: CornerShapes::default(),
            });
        }
        Ok(())
    }

    /// Paint a monochrome SVG into the scene for the next frame at the current stacking context.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_svg(
        &mut self,
        bounds: Bounds<Pixels>,
        path: SharedString,
        data: Option<&[u8]>,
        transformation: TransformationMatrix,
        color: Hsla,
        cx: &App,
    ) -> Result<()> {
        self.paint_animated_svg(bounds, path, data, transformation, None, color, cx)
    }

    /// Like [`Self::paint_svg`], with an `animation` the window applies before every
    /// present, so the view isn't re-rendered to advance it.
    pub(crate) fn paint_animated_svg(
        &mut self,
        bounds: Bounds<Pixels>,
        path: SharedString,
        data: Option<&[u8]>,
        transformation: TransformationMatrix,
        animation: Option<SpriteAnimation>,
        color: Hsla,
        cx: &App,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();

        let element_opacity = self.element_opacity();
        let bounds = self.snap_bounds(bounds);

        let params = RenderSvgParams {
            path,
            size: bounds.size.map(|pixels| {
                DevicePixels::from((pixels.0 * SMOOTH_SVG_SCALE_FACTOR).ceil() as i32)
            }),
        };

        let Some(tile) =
            self.sprite_atlas
                .get_or_insert_with(params.clone().into(), &mut || {
                    let Some((size, bytes)) = cx.svg_renderer.render_alpha_mask(&params, data)?
                    else {
                        return Ok(None);
                    };
                    Ok(Some((size, Cow::Owned(bytes))))
                })?
        else {
            return Ok(());
        };
        let content_mask = self.snapped_content_mask();
        let svg_bounds = Bounds {
            origin: bounds.center()
                - Point::new(
                    ScaledPixels(tile.bounds.size.width.0 as f32 / SMOOTH_SVG_SCALE_FACTOR / 2.),
                    ScaledPixels(tile.bounds.size.height.0 as f32 / SMOOTH_SVG_SCALE_FACTOR / 2.),
                ),
            size: tile
                .bounds
                .size
                .map(|value| ScaledPixels(value.0 as f32 / SMOOTH_SVG_SCALE_FACTOR)),
        };
        let final_bounds = svg_bounds
            .map_origin(|value| ScaledPixels(round_half_toward_zero(value.0)))
            .map_size(|size| size.ceil());

        let sprite = MonochromeSprite {
            order: 0,
            raw_coverage: false.into(),
            animation: SpriteAnimationId::NONE,
            pad: 0,
            bounds: final_bounds,
            content_mask,
            color: color.opacity(element_opacity),
            tile,
            // The caller's own matrix (gpui's `Svg::with_transformation`)
            // composed under whatever CSS `transform` an ancestor pushed.
            transformation: self.element_transform.compose(transformation),
        };
        match animation {
            Some(animation) => self
                .next_frame
                .scene
                .insert_animated_sprite(sprite, animation.under(self.element_transform)),
            None => self.next_frame.scene.insert_primitive(sprite),
        }

        Ok(())
    }

    /// Paint an image into the scene for the next frame at the current z-index.
    /// This method will panic if the frame_index is not valid
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    /// Paint an image into `bounds`, positioning and scaling it according to `image_bounds`.
    ///
    /// vue-native: with an [`ImageResampler`] installed, an image that is not
    /// [`RenderImage::dynamic`] may be drawn from the smaller copy it returns.
    ///
    /// The visible region rendered is `bounds.intersect(&image_bounds)`, with `corner_radii`
    /// applied to `bounds`.
    pub fn paint_image(
        &mut self,
        bounds: Bounds<Pixels>,
        image_bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        data: Arc<RenderImage>,
        frame_index: usize,
        grayscale: bool,
    ) -> Result<()> {
        self.paint_image_sampled(
            bounds,
            image_bounds,
            corner_radii,
            data,
            frame_index,
            grayscale,
            crate::ImageSampling::Linear,
        )
    }

    pub(crate) fn paint_image_sampled(
        &mut self,
        bounds: Bounds<Pixels>,
        image_bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
        data: Arc<RenderImage>,
        frame_index: usize,
        grayscale: bool,
        sampling: crate::ImageSampling,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();

        let visible_bounds = bounds.intersect(&image_bounds);
        if visible_bounds.size.width <= Pixels::ZERO || visible_bounds.size.height <= Pixels::ZERO {
            return Ok(());
        }
        if image_bounds.size.width <= Pixels::ZERO || image_bounds.size.height <= Pixels::ZERO {
            return Ok(());
        }

        // vue-native: an image drawn well below its own size is drawn from the
        // host's smaller copy, when it has one (see `ImageResampler`).
        let (data, frame_index) = match IMAGE_RESAMPLER.get() {
            Some(resample) if !data.is_dynamic() => {
                let scale = self.scale_factor();
                let device = size(
                    DevicePixels((image_bounds.size.width.0 * scale).round() as i32),
                    DevicePixels((image_bounds.size.height.0 * scale).round() as i32),
                );
                match resample(&data, frame_index, device) {
                    Some(smaller) => (smaller, 0),
                    None => (data, frame_index),
                }
            }
            _ => (data, frame_index),
        };

        let params = RenderImageParams {
            image_id: data.id,
            frame_index,
        };

        let tile = self
            .sprite_atlas
            .get_or_insert_with(params.into(), &mut || {
                Ok(data
                    .as_bytes(frame_index)
                    .map(|bytes| (data.size(frame_index), Cow::Borrowed(bytes))))
            })?;
        let Some(tile) = tile else {
            return Ok(());
        };

        let visible_bounds_snapped = self.snap_bounds(visible_bounds);
        let sampling_mode = sampling.mode(
            tile.bounds.size,
            image_bounds.size.scale(self.scale_factor()),
            self.element_transform,
        );

        let sub_tile = if visible_bounds == image_bounds {
            tile
        } else {
            let x_offset_ratio =
                (visible_bounds.origin.x - image_bounds.origin.x) / image_bounds.size.width;
            let y_offset_ratio =
                (visible_bounds.origin.y - image_bounds.origin.y) / image_bounds.size.height;
            let width_ratio = visible_bounds.size.width / image_bounds.size.width;
            let height_ratio = visible_bounds.size.height / image_bounds.size.height;

            let tile_origin_x = tile.bounds.origin.x.0;
            let tile_origin_y = tile.bounds.origin.y.0;
            let tile_width = tile.bounds.size.width.0;
            let tile_height = tile.bounds.size.height.0;

            let crop = |origin: i32, native: i32, offset: f32, fraction: f32| {
                let far = origin + native;
                let width = (fraction * native as f32).round() as i32;
                if sampling != crate::ImageSampling::Linear && native > 0 && width == 0 {
                    // A cover crop narrower than one texel still shows its central texel.
                    let center = ((offset + fraction * 0.5) * native as f32).floor() as i32;
                    return ((origin + center).clamp(origin, far - 1), 1);
                }
                let start = (origin + (offset * native as f32).round() as i32).clamp(origin, far);
                (start, width.min(far - start).max(0))
            };
            let (clamped_origin_x, clamped_width) =
                crop(tile_origin_x, tile_width, x_offset_ratio, width_ratio);
            let (clamped_origin_y, clamped_height) =
                crop(tile_origin_y, tile_height, y_offset_ratio, height_ratio);

            AtlasTile {
                bounds: Bounds {
                    origin: point(
                        DevicePixels(clamped_origin_x),
                        DevicePixels(clamped_origin_y),
                    ),
                    size: size(DevicePixels(clamped_width), DevicePixels(clamped_height)),
                },
                ..tile
            }
        };

        if sampling != crate::ImageSampling::Linear
            && (sub_tile.bounds.size.width.0 <= 0 || sub_tile.bounds.size.height.0 <= 0)
        {
            return Ok(());
        }
        let content_mask = self.snapped_content_mask();
        let corner_radii = corner_radii
            .clamp_radii_for_quad_size(visible_bounds.size)
            .scale(self.scale_factor());
        let opacity = self.element_opacity();

        let (headroom, signed) = self.element_image_headroom;
        let headroom =
            (sub_tile.texture_id.kind == AtlasTextureKind::PolychromeHdr).then_some(headroom);
        self.next_frame.scene.insert_primitive(PolychromeSprite {
            order: 0,
            pad: PolychromeSprite::sampling_word(headroom, sampling_mode, signed),
            grayscale: grayscale.into(),
            bounds: visible_bounds_snapped,
            content_mask,
            corner_radii,
            tile: sub_tile,
            opacity,
            transformation: self.element_transform,
            tint: self.element_image_tint,
            corner_shapes: CornerShapes::default(),
        });
        Ok(())
    }

    /// Paint a surface into the scene for the next frame at the current z-index.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub fn paint_surface(
        &mut self,
        bounds: Bounds<Pixels>,
        image_buffer: CFRetained<CVPixelBuffer>,
    ) {
        use crate::PaintSurface;

        self.invalidator.debug_assert_paint();

        let bounds = self.snap_bounds(bounds);
        let content_mask = self.snapped_content_mask();
        self.next_frame.scene.insert_primitive(PaintSurface {
            order: 0,
            bounds,
            content_mask,
            image_buffer,
        });
    }

    /// Fills the sprite-atlas tile that backs `data` from a texture that is
    /// already in the renderer's own GPU memory, with no CPU round trip.
    ///
    /// `data` is used for its **identity and its size only** — its pixel buffer
    /// is never read on this path, so a producer that decodes onto the GPU can
    /// keep one zero-filled `RenderImage` alive for the life of the element and
    /// overwrite its tile every frame. `paint_image` then finds the tile
    /// already populated and never runs its `build` closure.
    ///
    /// Returns `Ok(false)` when the platform has no GPU path or refused the
    /// texture (wrong device, wrong format, too small) — the caller is expected
    /// to fall back to a `RenderImage` carrying real bytes. This is not a paint
    /// method: call it from a frame pump, before the draw that paints the image.
    ///
    /// # Contract
    ///
    /// See [`PlatformAtlas::upload_from_gpu`]. On Windows `texture` must be an
    /// `ID3D11Texture2D` on the device `gpui_windows::renderer_d3d11_device()`
    /// publishes, in `DXGI_FORMAT_B8G8R8A8_UNORM`, at least as large as
    /// `data.size(frame_index)`.
    pub fn upload_image_from_gpu(
        &mut self,
        data: &RenderImage,
        frame_index: usize,
        texture: GpuTextureHandle,
    ) -> Result<bool> {
        Ok(
            self.write_image_tile(data, frame_index, TileSource::Gpu(texture))?
                != TileWrite::Refused,
        )
    }

    /// vue-native fork: writes a new frame into the sprite-atlas tile that backs
    /// `image`, outside any draw, and says whether the frame already drawn will
    /// show it.
    ///
    /// The tile is keyed by `image.id`. A producer that keeps one id for the
    /// life of a picture (a zero-copy video placeholder, or
    /// [`RenderImage::successor`] for CPU frames) keeps one tile, and the
    /// scene that painted it samples whatever was written last. When the write
    /// lands [`TileWrite::InPlace`], [`Window::request_present`] shows it with
    /// no layout, prepaint or paint. The size is `image.size(frame_index)`.
    /// Call it from a frame callback, before the frame's draw, never during one.
    ///
    /// `TileSource::Bytes` writes `image`'s own pixels (premultiplied BGRA).
    /// It always succeeds: a backend with no in-place path re-inserts the key,
    /// which reports [`TileWrite::Placed`]. `TileSource::Gpu` has the contract
    /// of [`PlatformAtlas::upload_from_gpu`] and reports
    /// [`TileWrite::Refused`] where that returns `None`.
    pub fn write_image_tile(
        &mut self,
        image: &RenderImage,
        frame_index: usize,
        source: TileSource,
    ) -> Result<TileWrite> {
        let key: AtlasKey = RenderImageParams {
            image_id: image.id,
            frame_index,
        }
        .into();
        let size = image.size(frame_index);
        let before = self.sprite_atlas.tile(&key);
        let after = match source {
            TileSource::Gpu(texture) => {
                match self.sprite_atlas.upload_from_gpu(&key, size, texture)? {
                    Some(tile) => tile,
                    None => return Ok(TileWrite::Refused),
                }
            }
            TileSource::Bytes => {
                let bytes = image
                    .as_bytes(frame_index)
                    .ok_or_else(|| anyhow!("write_image_tile: no frame {frame_index}"))?;
                match self.sprite_atlas.write_bytes(&key, size, bytes)? {
                    Some(tile) => tile,
                    None => {
                        self.sprite_atlas.remove(&key);
                        self.sprite_atlas
                            .get_or_insert_with(key, &mut || {
                                Ok(Some((size, Cow::Borrowed(bytes))))
                            })?
                            .ok_or_else(|| anyhow!("write_image_tile: the atlas took no tile"))?;
                        return Ok(TileWrite::Placed);
                    }
                }
            }
        };
        Ok(match before {
            Some(tile) if tile == after => TileWrite::InPlace,
            _ => TileWrite::Placed,
        })
    }

    /// vue-native fork: [`Window::write_image_tile`] from RGBA half floats in linear extended
    /// sRGB, into an [`AtlasTextureKind::PolychromeHdr`] tile. [`TileWrite::Refused`] from a
    /// backend without HDR tiles.
    pub fn write_image_tile_rgba16f(
        &mut self,
        image: &RenderImage,
        frame_index: usize,
        halves: &[u16],
    ) -> Result<TileWrite> {
        let key: AtlasKey = RenderImageParams {
            image_id: image.id,
            frame_index,
        }
        .into();
        let before = self.sprite_atlas.tile(&key);
        // SAFETY: a u16 slice is readable as twice as many bytes; every target is little-endian.
        let bytes = unsafe {
            std::slice::from_raw_parts(halves.as_ptr().cast::<u8>(), std::mem::size_of_val(halves))
        };
        let Some(after) =
            self.sprite_atlas
                .write_hdr_bytes(&key, image.size(frame_index), bytes)?
        else {
            return Ok(TileWrite::Refused);
        };
        Ok(match before {
            Some(tile) if tile == after => TileWrite::InPlace,
            _ => TileWrite::Placed,
        })
    }

    /// Writes a GPU frame while retaining its producer until the asynchronous
    /// atlas copy completes. See [`PlatformAtlas::upload_from_d3d12`].
    pub fn write_image_tile_d3d12(
        &mut self,
        image: &RenderImage,
        frame_index: usize,
        texture: crate::D3D12TextureHandle,
        owner: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<TileWrite> {
        let key: AtlasKey = RenderImageParams {
            image_id: image.id,
            frame_index,
        }
        .into();
        let before = self.sprite_atlas.tile(&key);
        let Some(after) =
            self.sprite_atlas
                .upload_from_d3d12(&key, image.size(frame_index), texture, owner)?
        else {
            return Ok(TileWrite::Refused);
        };
        Ok(match before {
            Some(tile) if tile == after => TileWrite::InPlace,
            _ => TileWrite::Placed,
        })
    }

    /// vue-native fork: [`Window::write_image_tile`] from a finished Metal
    /// texture. See [`PlatformAtlas::upload_from_metal`].
    pub fn write_image_tile_metal(
        &mut self,
        image: &RenderImage,
        frame_index: usize,
        texture: GpuTextureHandle,
        ready: Option<(*mut std::ffi::c_void, u64)>,
        owner: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<TileWrite> {
        let key: AtlasKey = RenderImageParams {
            image_id: image.id,
            frame_index,
        }
        .into();
        let before = self.sprite_atlas.tile(&key);
        let Some(after) = self.sprite_atlas.upload_from_metal(
            &key,
            image.size(frame_index),
            texture,
            ready,
            owner,
        )?
        else {
            return Ok(TileWrite::Refused);
        };
        Ok(match before {
            Some(tile) if tile == after => TileWrite::InPlace,
            _ => TileWrite::Placed,
        })
    }

    /// vue-native fork: presents the frame already drawn once more, with no
    /// layout, prepaint or paint: the renderer encodes the same scene again, so
    /// an atlas tile overwritten in place since ([`Window::write_image_tile`],
    /// [`TileWrite::InPlace`]) shows its new pixels. From an `on_next_frame`
    /// callback it takes effect in that frame; elsewhere, on the next one. A
    /// frame that draws anyway presents what it drew.
    pub fn request_present(&self) {
        self.needs_present.set(true);
        self.invalidator.wake_platform();
    }

    /// Removes an image from the sprite atlas.
    pub fn drop_image(&mut self, data: Arc<RenderImage>) -> Result<()> {
        for frame_index in 0..data.frame_count() {
            let params = RenderImageParams {
                image_id: data.id,
                frame_index,
            };

            self.sprite_atlas.remove(&params.into());
        }

        Ok(())
    }

    /// vue-native fork: this window's sprite atlas footprint (pages and bytes
    /// per texture kind, keys, image tiles), for an embedder's memory report.
    /// `None` when the platform's atlas does not keep count.
    pub fn sprite_atlas_stats(&self) -> Option<AtlasStats> {
        self.sprite_atlas.stats()
    }

    /// Reports a live atlas tile on backends supporting GPU image imports.
    pub fn has_image_atlas_tile(&self, data: &RenderImage, frame_index: usize) -> bool {
        self.sprite_atlas
            .tile(
                &RenderImageParams {
                    image_id: data.id,
                    frame_index,
                }
                .into(),
            )
            .is_some()
    }

    /// Returns whether every frame of an image is present in the sprite atlas.
    #[cfg(any(test, feature = "test-support"))]
    pub fn has_image_atlas_entry(&self, data: &RenderImage) -> bool {
        data.frame_count() > 0
            && (0..data.frame_count()).all(|frame_index| {
                self.sprite_atlas.contains(
                    &RenderImageParams {
                        image_id: data.id,
                        frame_index,
                    }
                    .into(),
                )
            })
    }

    /// Enable node retention for this window before its first layout request.
    /// Other windows reuse layout nodes through the default GPUI cache.
    pub fn vn_enable_retained_layout(&mut self) {
        self.layout_engine.as_mut().unwrap().enable_retention();
    }

    /// Enable counters only while a profiling capture is active.
    pub fn vn_profile_retained_layout(&mut self, enabled: bool) {
        self.layout_engine
            .as_mut()
            .unwrap()
            .profile_retention(enabled);
    }

    /// Drain this window's retention counters, or None while profiling is off.
    pub fn vn_take_retained_layout_stats(&mut self) -> Option<crate::VnRetainedLayoutStats> {
        self.layout_engine.as_mut().unwrap().take_retention_stats()
    }

    /// Add a node to the layout tree for the current frame. Takes the `Style` of the element for which
    /// layout is being requested, along with the layout ids of any children. This method is called during
    /// calls to the [`Element::request_layout`] trait method and enables any element to participate in layout.
    ///
    /// This method should only be called as part of the request_layout or prepaint phase of element drawing.
    #[must_use]
    pub fn request_layout(
        &mut self,
        style: Style,
        children: impl IntoIterator<Item = LayoutId>,
        cx: &mut App,
    ) -> LayoutId {
        self.invalidator.debug_assert_prepaint();

        cx.layout_id_buffer.clear();
        cx.layout_id_buffer.extend(children);
        let rem_size = self.rem_size();
        let scale_factor = self.scale_factor();

        let engine = self.layout_engine.as_mut().unwrap();
        if engine.retention_enabled() {
            engine.request_retained_layout(
                self.element_id_stack.global_id(),
                &style,
                rem_size,
                scale_factor,
                &cx.layout_id_buffer,
            )
        } else {
            engine.request_cached_layout(
                self.element_id_stack.hash(),
                &style,
                rem_size,
                scale_factor,
                &cx.layout_id_buffer,
            )
        }
    }

    /// Add a node to the layout tree for the current frame. Instead of taking a `Style` and children,
    /// this variant takes a function that is invoked during layout so you can use arbitrary logic to
    /// determine the element's size.
    ///
    /// The given closure is invoked at layout time with the known dimensions and available space and
    /// returns a `Size`. It is invoked every frame; see [`Self::request_keyed_measured_layout`] to
    /// keep the measured sizes while what they depend on is unchanged.
    ///
    /// This method should only be called as part of the request_layout or prepaint phase of element drawing.
    pub fn request_measured_layout<F>(&mut self, style: Style, measure: F) -> LayoutId
    where
        F: Fn(Size<Option<Pixels>>, Size<AvailableSpace>, &mut Window, &mut App) -> Size<Pixels>
            + 'static,
    {
        self.request_measured_layout_with_baseline(style, None, measure)
    }

    /// Also supplies the leaf baseline for CSS baseline alignment.
    pub fn request_measured_layout_with_baseline<F>(
        &mut self,
        style: Style,
        baseline: Option<Pixels>,
        measure: F,
    ) -> LayoutId
    where
        F: Fn(Size<Option<Pixels>>, Size<AvailableSpace>, &mut Window, &mut App) -> Size<Pixels>
            + 'static,
    {
        self.request_keyed_measure_with_baseline(
            &style,
            baseline,
            (),
            |_, _| false,
            move |_, known_dimensions, available_space, _, window, cx| {
                measure(known_dimensions, available_space, window, cx)
            },
        )
    }

    /// Like [`Self::request_measured_layout`], but `key` must describe everything the size depends
    /// on besides the known dimensions and available space: while it equals the key the element's
    /// node was last measured with, the sizes measured then can be used without calling `measure`
    /// again, and the node doesn't need to be laid out again.
    ///
    /// Do not pass a constant key such as `()` unless the measure function's result truly never
    /// changes for a given available space; use [`Self::request_measured_layout`] instead.
    ///
    /// This method should only be called as part of the request_layout or prepaint phase of element drawing.
    pub fn request_keyed_measured_layout<K, F>(
        &mut self,
        style: Style,
        key: K,
        measure: F,
    ) -> LayoutId
    where
        K: PartialEq + 'static,
        F: Fn(Size<Option<Pixels>>, Size<AvailableSpace>, &mut Window, &mut App) -> Size<Pixels>
            + 'static,
    {
        self.request_keyed_measure(
            &style,
            key,
            |key, previous| key == previous,
            move |_, known_dimensions, available_space, _, window, cx| {
                measure(known_dimensions, available_space, window, cx)
            },
        )
    }

    /// Like [`Self::request_keyed_measured_layout`], but `reuse` decides whether a key measures
    /// the same as the previous one, and `measure` is given the key and whether this is
    /// the node's final measurement rather than a sizing probe.
    pub(crate) fn request_keyed_measure<K, F>(
        &mut self,
        style: &Style,
        key: K,
        reuse: fn(&mut K, &mut K) -> bool,
        measure: F,
    ) -> LayoutId
    where
        K: 'static,
        F: FnMut(
                &K,
                Size<Option<Pixels>>,
                Size<AvailableSpace>,
                bool,
                &mut Window,
                &mut App,
            ) -> Size<Pixels>
            + 'static,
    {
        self.request_keyed_measure_with_baseline(style, None, key, reuse, measure)
    }

    pub(crate) fn request_keyed_measure_with_baseline<K, F>(
        &mut self,
        style: &Style,
        baseline: Option<Pixels>,
        key: K,
        reuse: fn(&mut K, &mut K) -> bool,
        mut measure: F,
    ) -> LayoutId
    where
        K: 'static,
        F: FnMut(
                &K,
                Size<Option<Pixels>>,
                Size<AvailableSpace>,
                bool,
                &mut Window,
                &mut App,
            ) -> Size<Pixels>
            + 'static,
    {
        self.invalidator.debug_assert_prepaint();

        let rem_size = self.rem_size();
        let scale_factor = self.scale_factor();
        if self.layout_engine.as_ref().unwrap().retention_enabled() {
            let scope = self.element_id_stack.global_id();
            return self
                .layout_engine
                .as_mut()
                .unwrap()
                .request_retained_measure(
                    scope,
                    style,
                    rem_size,
                    scale_factor,
                    baseline,
                    move |known, available, final_layout, window, cx| {
                        measure(&key, known, available, final_layout, window, cx)
                    },
                );
        }
        let scope = self.element_id_stack.hash();
        self.layout_engine.as_mut().unwrap().request_keyed_measure(
            scope,
            style,
            rem_size,
            scale_factor,
            baseline,
            key,
            reuse,
            measure,
        )
    }

    /// Drops the layout nodes kept from earlier frames, so the next frame builds its
    /// layout tree from scratch.
    #[cfg(test)]
    pub(crate) fn clear_layout_cache(&mut self) {
        self.layout_engine.as_mut().unwrap().clear_layout_cache();
    }

    #[cfg(test)]
    pub(crate) fn layout_node_count(&self) -> usize {
        self.layout_engine.as_ref().unwrap().node_count()
    }

    /// Compute the layout for the given id within the given available space.
    /// This method is called for its side effect, typically by the framework prior to painting.
    /// After calling it, you can request the bounds of the given layout node id or any descendant.
    ///
    /// This method should only be called as part of the prepaint phase of element drawing.
    pub fn compute_layout(
        &mut self,
        layout_id: LayoutId,
        available_space: Size<AvailableSpace>,
        cx: &mut App,
    ) {
        self.invalidator.debug_assert_prepaint();

        let mut layout_engine = self.layout_engine.take().unwrap();
        layout_engine.compute_layout(layout_id, available_space, self, cx);
        self.layout_engine = Some(layout_engine);
    }

    /// vue-native fork: the unrounded device-pixel origin of a node whose bounds were read this frame.
    pub(crate) fn vn_unrounded_layout_origin(&self, layout_id: LayoutId) -> Option<Point<f32>> {
        self.layout_engine.as_ref()?.vn_unrounded_origin(layout_id)
    }

    /// vue-native fork: a laid-out node's border-box size before snapping to device pixels, which
    /// [`crate::Style::vn_exact_size`] takes to reproduce it.
    pub fn vn_unrounded_layout_size(&self, layout_id: LayoutId) -> Option<Size<Pixels>> {
        self.layout_engine
            .as_ref()?
            .vn_unrounded_size(layout_id, self.scale_factor())
    }

    /// vue-native fork: see [`TaffyLayoutEngine::vn_set_root_origin`].
    pub(crate) fn vn_set_layout_root_origin(&mut self, root: LayoutId, origin: Point<f32>) {
        if let Some(engine) = self.layout_engine.as_mut() {
            engine.vn_set_root_origin(root, origin);
        }
    }

    /// vue-native fork: whether the layout node is out of flow (`position:
    /// absolute`).
    pub fn layout_is_absolute(&self, layout_id: LayoutId) -> bool {
        self.layout_engine
            .as_ref()
            .is_some_and(|engine| engine.is_absolute(layout_id))
    }

    /// The containing block's percentage basis for a box in the current prepaint, in logical pixels.
    pub fn vn_percentage_basis(&self, layout_id: LayoutId) -> Option<Size<Pixels>> {
        self.layout_engine
            .as_ref()?
            .percentage_basis(layout_id, self.scale_factor())
    }

    /// Obtain the bounds computed for the given LayoutId relative to the window. This method will usually be invoked by
    /// GPUI itself automatically in order to pass your element its `Bounds` automatically.
    ///
    /// This method should only be called as part of element drawing.
    pub fn layout_bounds(&mut self, layout_id: LayoutId) -> Bounds<Pixels> {
        self.invalidator.debug_assert_prepaint();

        let scale_factor = self.scale_factor();
        let mut bounds = self
            .layout_engine
            .as_mut()
            .unwrap()
            .layout_bounds(layout_id, scale_factor)
            .map(Into::into);
        bounds.origin += self
            .element_offset()
            .map(|v| vn_snap_offset(v, scale_factor));
        bounds
    }

    /// This method should be called during `prepaint`. You can use
    /// the returned [Hitbox] during `paint` or in an event handler
    /// to determine whether the inserted hitbox was the topmost.
    ///
    /// This method should only be called as part of the prepaint phase of element drawing.
    pub fn insert_hitbox(&mut self, bounds: Bounds<Pixels>, behavior: HitboxBehavior) -> Hitbox {
        self.invalidator.debug_assert_prepaint();

        let content_mask = self.content_mask();
        let id = self.next_hitbox_id;
        self.next_hitbox_id = self.next_hitbox_id.next();
        let hitbox = Hitbox {
            id,
            bounds,
            content_mask,
            behavior,
            // Whatever CSS `transform` the paint walk is inside. Prepaint
            // pushes the same matrix paint does, so a rotated element's hitbox
            // knows it is rotated (see `Frame::hit_test`).
            transformation: self.element_transform,
            vn_clip: self.vn_clip_stack.clone(),
        };
        self.next_frame.hitboxes.push(hitbox.clone());
        // vue-native fork.
        if self.vn_hitbox_tag != 0 {
            self.next_frame
                .vn_tagged_hitboxes
                .push((self.vn_hitbox_tag, hitbox.clone()));
        }
        hitbox
    }

    /// vue-native fork: tag every hitbox inserted from now until the tag is set
    /// back, with an embedder node id. Returns the previous tag, which the
    /// caller must restore — the pair brackets one node's prepaint, so a child
    /// tags itself and hands the parent's tag back on the way out.
    ///
    /// `0` disables tagging. See [`Frame::vn_tagged_hitboxes`].
    pub fn set_hitbox_tag(&mut self, tag: u32) -> u32 {
        mem::replace(&mut self.vn_hitbox_tag, tag)
    }

    /// vue-native fork: [`Window::set_hitbox_tag`] for the duration of `f`,
    /// which prepaints one embedder node, answering also the node's whole CSS
    /// `transform` (its ancestors' composed with its own) when it has one of
    /// its own. `None` means its picture moved only with its ancestors', by
    /// [`Window::element_transform`] as it stood before `f`.
    ///
    /// "The node's own" is the FIRST element to prepaint inside `f`: the
    /// node's element runs before anything inside it, and what it builds
    /// internally under the same tag (a `::before` box, a list marker) after,
    /// so a transformed pseudo-element does not move its node.
    pub fn with_hitbox_tag<R>(
        &mut self,
        tag: u32,
        f: impl FnOnce(&mut Self) -> R,
    ) -> (R, Option<TransformationMatrix>) {
        let tag = mem::replace(&mut self.vn_hitbox_tag, tag);
        let fresh = mem::replace(&mut self.vn_tag_fresh, true);
        let noted = self.vn_tag_transform.take();
        let result = f(self);
        let own = mem::replace(&mut self.vn_tag_transform, noted);
        self.vn_tag_fresh = fresh;
        self.vn_hitbox_tag = tag;
        (result, own)
    }

    /// vue-native fork: called by every element's prepaint once its own
    /// `transform` is pushed. The first one inside a
    /// [`Window::with_hitbox_tag`] is the tagged node's.
    pub(crate) fn note_tagged_transform(&mut self, own_is_unit: bool) {
        if self.vn_tag_fresh {
            self.vn_tag_fresh = false;
            if !own_is_unit {
                self.vn_tag_transform = Some(self.element_transform);
            }
        }
    }

    /// vue-native fork: the axis-aligned bounding box of `bounds` (logical
    /// pixels) under `matrix` (device space, as [`Window::element_transform`]
    /// is) — the rectangle a browser's `getBoundingClientRect()` reports for a
    /// transformed box.
    pub fn transformed_bounds(
        &self,
        matrix: TransformationMatrix,
        bounds: Bounds<Pixels>,
    ) -> Bounds<Pixels> {
        transform_bounds(matrix, bounds, self.scale_factor)
    }

    /// vue-native fork: give EVERY element a hitbox, not only an interactive
    /// one, so that [`Window::tagged_hitbox`] can answer for any node. Costs
    /// one `Hitbox` per element per frame and the same number of rectangle
    /// tests per mouse move, so it is opt-in; a dev host turns it on at boot
    /// and a shipped one never does.
    pub fn set_tag_every_hitbox(&mut self, on: bool) {
        self.vn_tag_every_hitbox = on;
    }

    /// vue-native fork: is [`Window::set_tag_every_hitbox`] on?
    pub fn tags_every_hitbox(&self) -> bool {
        self.vn_tag_every_hitbox
    }

    /// vue-native fork: the hitbox the RENDERED frame made for the element
    /// tagged `tag` — the handle [`Hitbox::is_hovered_at`] takes.
    ///
    /// The first entry wins: an element's own hitbox is inserted before any box
    /// its subtree makes, and boxes a node's build produces internally (a
    /// pseudo-element, a list marker) carry the same tag. A pick
    /// ([`Window::vn_insert_pick`]) is not a hitbox and is passed over.
    pub fn tagged_hitbox(&self, tag: u32) -> Option<&Hitbox> {
        self.rendered_frame
            .vn_tagged_hitboxes
            .iter()
            .find(|(t, hitbox)| *t == tag && hitbox.id != HitboxId::VN_PICK)
            .map(|(_, hitbox)| hitbox)
    }

    /// vue-native fork: the embedder tags of the hitboxes under `position` in
    /// the RENDERED frame, topmost first — the order a press resolves in
    /// ([`Frame::hit_test`], so a deferred draw's boxes sort where it paints).
    /// A hitbox no node tagged is left out; a node with several boxes there
    /// appears once per box.
    ///
    /// An embedder asks it to learn which of ITS nodes is on top under the
    /// pointer, which gpui's own answer (`Hitbox::is_hovered`, true for every
    /// box under the pointer) cannot say. One hit test plus one pass over the
    /// frame's tagged boxes: meant for a press or a drag, not for every mouse
    /// move.
    ///
    /// The PICK records ([`Window::vn_insert_pick`]) are boxes too, so with
    /// [`Window::set_vn_pick_every_box`] on this answers for every element,
    /// listening or not. It walks the tagged list in paint order itself rather
    /// than asking [`Frame::hit_test`], whose list has no picks; a
    /// `BlockMouse` box ends it, as it ends gpui's.
    ///
    /// A box tagged [`VN_TAG_PASSIVE`] is left out: it is a node's, but it is
    /// not where the node is (a scroll container's wheel viewport, which lies
    /// over the content it scrolls).
    pub fn vn_tags_at(&self, position: Point<Pixels>) -> Vec<u32> {
        let frame = &self.rendered_frame;
        let tagged = &frame.vn_tagged_hitboxes;
        let mut out = Vec::new();
        let mut visit = |(tag, hitbox): &(u32, Hitbox)| {
            if tag & VN_TAG_PASSIVE != 0
                || !Frame::box_contains(hitbox, position, self.scale_factor)
            {
                return true;
            }
            out.push(*tag);
            hitbox.behavior != HitboxBehavior::BlockMouse
        };
        match frame.vn_tagged_paint_order() {
            Some(order) => {
                for &ix in order.iter().rev() {
                    if !visit(&tagged[ix as usize]) {
                        break;
                    }
                }
            }
            None => {
                for entry in tagged.iter().rev() {
                    if !visit(entry) {
                        break;
                    }
                }
            }
        }
        out
    }

    /// vue-native fork: give an element that needs no hitbox a PICK record
    /// instead — its box, content mask, transform and tag, in
    /// [`Frame::vn_tagged_hitboxes`] only. gpui's own hit test (the one every
    /// mouse move runs) never sees a pick, so it costs a move nothing; it is
    /// there for [`Window::vn_tags_at`], which an embedder asks at a press to
    /// learn the topmost of ALL its elements, the way a browser targets an
    /// event. Replayed with the rest of a cached view's prepaint.
    pub fn set_vn_pick_every_box(&mut self, on: bool) {
        self.vn_pick_every_box = on;
    }

    /// vue-native fork: is [`Window::set_vn_pick_every_box`] on?
    pub fn vn_picks_every_box(&self) -> bool {
        self.vn_pick_every_box
    }

    /// vue-native fork: records a pick for `bounds` under the current tag
    /// (nothing outside a tag). Called where an element would insert its
    /// hitbox, so the content mask and transform are the ones a hitbox there
    /// would carry.
    pub fn vn_insert_pick(&mut self, bounds: Bounds<Pixels>) {
        self.invalidator.debug_assert_prepaint();
        if self.vn_hitbox_tag == 0 {
            return;
        }
        let hitbox = Hitbox {
            id: HitboxId::VN_PICK,
            bounds,
            content_mask: self.content_mask(),
            behavior: HitboxBehavior::Normal,
            transformation: self.element_transform,
            vn_clip: self.vn_clip_stack.clone(),
        };
        self.next_frame
            .vn_tagged_hitboxes
            .push((self.vn_hitbox_tag, hitbox));
    }

    /// vue-native fork: installs (or removes) the embedder's hit refiner.
    ///
    /// gpui hands a mouse event to EVERY hitbox under the pointer, so a box
    /// that listens takes a press through anything painted over it that does
    /// not, and a box that does not listen is never anybody's target. A
    /// browser targets the topmost element and bubbles from there. The
    /// refiner is run at the start of the dispatch of each press, release and
    /// wheel event, before any listener, and may narrow what the event is for
    /// with [`Window::vn_restrict_mouse_hit`]. Moves are not refined.
    pub fn set_vn_hit_refiner(&mut self, refiner: Option<VnHitRefiner>) {
        self.vn_hit_refiner = refiner;
    }

    /// vue-native fork: is a hit refiner installed?
    pub fn has_vn_hit_refiner(&self) -> bool {
        self.vn_hit_refiner.is_some()
    }

    /// vue-native fork: hands every [`PlatformInput::Touch`] to the embedder before gpui's
    /// gesture recognizer. When it returns true the touch is the embedder's and gpui does
    /// nothing more with it.
    pub fn set_vn_touch_handler(&mut self, handler: Option<VnTouchHandler>) {
        self.vn_touch_handler = handler;
    }

    /// vue-native fork: is a touch handler installed?
    pub fn has_vn_touch_handler(&self) -> bool {
        self.vn_touch_handler.is_some()
    }

    /// vue-native fork: the embedder says whether the mouse events it dispatches now stand for a
    /// finger. Widgets read [`Window::vn_touch_mouse`]: a finger dragging pans, it does not
    /// select text.
    pub fn set_vn_touch_mouse(&mut self, touch: bool) {
        self.vn_touch_mouse = touch;
    }

    /// vue-native fork: the mouse event being dispatched stands for a finger.
    pub fn vn_touch_mouse(&self) -> bool {
        self.vn_touch_mouse
    }

    /// vue-native fork: ends the left button's press without releasing it on anything: a
    /// `MouseUp` at `position` that hits no hitbox, so no element clicks, picks or drops, while
    /// the listeners that track a press (a drag, a capture) see it end. Listeners that act on any
    /// release regardless of what is hovered read [`Window::vn_press_cancelled`].
    pub fn vn_cancel_press(
        &mut self,
        position: Point<Pixels>,
        click_count: usize,
        cx: &mut App,
    ) -> DispatchEventResult {
        self.vn_cancelling_press = true;
        let modifiers = self.modifiers;
        let result = self.dispatch_event(
            PlatformInput::MouseUp(MouseUpEvent {
                button: MouseButton::Left,
                position,
                modifiers,
                click_count,
            }),
            cx,
        );
        self.vn_cancelling_press = false;
        result
    }

    fn dispatch_cancelled_releases(&mut self, pending: &Cell<Vec<MouseUpEvent>>, cx: &mut App) {
        for up in pending.take() {
            self.dispatch_event(PlatformInput::MouseUp(up), cx);
        }
    }

    /// The current release cancels the press, including when the platform loses mouse capture.
    pub fn vn_press_cancelled(&self) -> bool {
        self.vn_cancelling_press
    }

    /// vue-native fork: dispatches an event the embedder synthesized from touch (a pinch, say)
    /// without moving the mouse: the pointer position, whether it is inside and what it hovers
    /// are what they were before.
    pub fn vn_dispatch_off_pointer(
        &mut self,
        event: PlatformInput,
        cx: &mut App,
    ) -> DispatchEventResult {
        let inside = self.pointer_inside;
        let position = self.mouse_position;
        let hit_test = mem::take(&mut self.mouse_hit_test);
        let effect_times = self.vn_effect_pointer.times();
        let result = self.dispatch_event(event, cx);
        self.pointer_inside = inside;
        self.mouse_position = position;
        self.mouse_hit_test = hit_test;
        // Effects saw no enter or move either.
        self.vn_effect_pointer.restore(effect_times, cx);
        result
    }

    /// vue-native fork: the platform's touch gesture feel (slop, long-press time, fling physics),
    /// for an embedder that recognizes touch gestures itself.
    pub fn vn_gesture_tuning(&self) -> GestureTuning {
        self.touch_gestures.tuning()
    }

    /// vue-native fork: which key event this window is dispatching — one
    /// number per key-down, key-up or modifiers change, taken before the
    /// keystroke interceptors run, so everything that hears one event (an
    /// interceptor, the capture listeners, the bubble listeners) reads the
    /// same number and the next event reads another.
    ///
    /// gpui hands a key event to every listener on the focus path, and an
    /// editor's interceptor sees it before any of them. An embedder that turns
    /// it into ONE event of its own (a browser's `keydown`, dispatched once at
    /// the focused element) records the number it dispatched for and lets the
    /// others pass. Interceptor order and listener order do not matter, and a
    /// listener whose element the first dispatch removed still reads the same
    /// number, because gpui walks the path it computed before any of them ran.
    pub fn vn_key_event_seq(&self) -> u64 {
        self.vn_key_event_seq
    }

    /// vue-native fork: is the pointer in this window? `false` once it has
    /// left (a `MouseExited`, the end of a file drag over it), `true` again at
    /// the next pointer event here. [`Window::mouse_position`] keeps the last
    /// position inside either way, so an embedder that decides hover itself
    /// (a browser's `:hover` and `mouseenter`, from its own hit test) asks
    /// this to know that nothing is hovered, as [`Hitbox::is_hovered`] does.
    pub fn vn_pointer_inside(&self) -> bool {
        self.pointer_inside
    }

    /// vue-native fork: a browser's pointer lock. Until [`Window::vn_unlock_pointer`], every
    /// mouse event is delivered at the position the pointer had now, and a move's motion is
    /// [`Window::vn_mouse_movement`]. Locking again changes the mode.
    pub fn vn_lock_pointer(&mut self, how: VnPointerLock) -> Result<(), crate::PointerLockError> {
        let anchor = match self.vn_pointer_lock.take() {
            Some((previous, anchor)) => {
                if matches!(previous, VnPointerLock::System { .. }) {
                    self.platform_window.unlock_pointer();
                }
                anchor
            }
            None => self.mouse_position,
        };
        if let VnPointerLock::System { unadjusted } = how {
            self.platform_window.lock_pointer(unadjusted)?;
        }
        self.vn_pointer_lock = Some((how, anchor));
        self.vn_raw_mouse_position = None;
        Ok(())
    }

    /// vue-native fork: releases [`Window::vn_lock_pointer`]'s lock, if any.
    pub fn vn_unlock_pointer(&mut self) {
        if let Some((VnPointerLock::System { .. }, _)) = self.vn_pointer_lock.take() {
            self.platform_window.unlock_pointer();
        }
        self.vn_raw_mouse_position = None;
    }

    /// vue-native fork: is the pointer still locked? The platform lets go by itself when the
    /// window loses activation.
    pub fn vn_pointer_locked(&self) -> bool {
        match self.vn_pointer_lock {
            Some((VnPointerLock::System { .. }, _)) => self.platform_window.is_pointer_locked(),
            Some((VnPointerLock::Simulated, _)) => true,
            None => false,
        }
    }

    /// vue-native fork: how far the mouse move being dispatched moved the pointer since the
    /// previous move, logical pixels: a browser's `movementX`/`movementY`. While the pointer is
    /// locked by the system it is the platform's measure (device counts when unadjusted).
    pub fn vn_mouse_movement(&self) -> Point<Pixels> {
        self.vn_mouse_movement
    }

    /// vue-native fork: the pen behind the latest pointer event ([`PlatformInput::Pen`]), or
    /// `None` once a mouse event arrives. A pen event is dispatched as its mouse event; its
    /// listeners read the stylus data here.
    pub fn vn_pen(&self) -> Option<&crate::PenInput> {
        self.vn_pen.as_ref()
    }

    fn vn_pin_to_pointer_lock(&mut self, mut event: PlatformInput) -> PlatformInput {
        let system = matches!(
            self.vn_pointer_lock,
            Some((VnPointerLock::System { .. }, _))
        );
        if system && !self.platform_window.is_pointer_locked() {
            self.vn_pointer_lock = None;
            self.vn_raw_mouse_position = None;
        }
        if let PlatformInput::MouseMove(mouse_move) = &event {
            let previous = self.vn_raw_mouse_position.replace(mouse_move.position);
            let motion = system.then(|| self.platform_window.take_pointer_motion());
            self.vn_mouse_movement = motion.flatten().unwrap_or_else(|| {
                previous.map_or_else(Point::default, |previous| mouse_move.position - previous)
            });
        }
        let Some((_, anchor)) = self.vn_pointer_lock else {
            return event;
        };
        match &mut event {
            PlatformInput::MouseMove(e) => e.position = anchor,
            PlatformInput::MouseDown(e) => e.position = anchor,
            PlatformInput::MouseUp(e) if e.click_count != 0 => e.position = anchor,
            PlatformInput::Scroll(e) => e.position = anchor,
            PlatformInput::MouseExited(e) => e.position = anchor,
            _ => {}
        }
        event
    }

    /// vue-native fork: will this frame draw the window? `true` once anything
    /// invalidated it since its last draw (a notify, a `refresh`, a resize).
    /// An embedder with work that must follow the frame's layout and precede
    /// its paint (a browser's ResizeObserver delivery) draws the window itself
    /// from an `on_next_frame` callback when this is set; the frame then finds
    /// it clean and presents what that draw produced.
    pub fn vn_is_dirty(&self) -> bool {
        self.invalidator.is_dirty()
    }

    /// vue-native fork: for the mouse event being dispatched, keep only the
    /// hitboxes whose tag `keep` accepts (an untagged hitbox is not the
    /// embedder's and stays). With `add`, the accepted tags' boxes that do
    /// NOT contain the pointer join the hovered set as well: a browser's
    /// event reaches every ancestor of its target, wherever their boxes are.
    ///
    /// Only meant from inside a [`VnHitRefiner`]. The next frame or the next
    /// mouse event recomputes the hit test from geometry.
    pub fn vn_restrict_mouse_hit(&mut self, keep: &dyn Fn(u32) -> bool, add: bool) {
        let frame = &self.rendered_frame;
        let mut tag_of: FxHashMap<HitboxId, u32> = FxHashMap::default();
        // A passive box is judged by the node it belongs to.
        for (tag, hitbox) in &frame.vn_tagged_hitboxes {
            if hitbox.id != HitboxId::VN_PICK {
                tag_of.entry(hitbox.id).or_insert(tag & !VN_TAG_PASSIVE);
            }
        }
        let old = mem::take(&mut self.mouse_hit_test);
        let mut ids: SmallVec<[HitboxId; 8]> = SmallVec::new();
        let mut hover = 0;
        for (ix, id) in old.ids.iter().enumerate() {
            if tag_of.get(id).is_none_or(|tag| keep(*tag)) {
                ids.push(*id);
                if ix < old.hover_hitbox_count {
                    hover += 1;
                }
            }
        }
        // Nothing was cut from hover by a `BlockMouseExceptScroll` box: the
        // added boxes are hovered too.
        let all_hovered = old.hover_hitbox_count == old.ids.len();
        if add {
            for (tag, hitbox) in &frame.vn_tagged_hitboxes {
                if hitbox.id != HitboxId::VN_PICK
                    && keep(tag & !VN_TAG_PASSIVE)
                    && !ids.contains(&hitbox.id)
                {
                    ids.push(hitbox.id);
                }
            }
        }
        if all_hovered {
            hover = ids.len();
        }
        self.mouse_hit_test = HitTest {
            ids,
            hover_hitbox_count: hover,
        };
    }

    /// Resolves native caption behavior at a point in the current painted frame.
    /// This does not reuse or modify the hit set narrowed for a DOM input event.
    pub fn window_control_area_at(&self, position: Point<Pixels>) -> Option<WindowControlArea> {
        for hitbox in self.rendered_frame.topmost_hitboxes() {
            if !Frame::box_contains(hitbox, position, self.scale_factor) {
                continue;
            }
            if let Some((area, _)) = self
                .rendered_frame
                .window_control_hitboxes
                .iter()
                .find(|(_, control)| control.id == hitbox.id)
            {
                return Some(*area);
            }
            if hitbox.behavior == HitboxBehavior::BlockMouse {
                break;
            }
        }
        None
    }

    /// Set a hitbox which will act as a control area of the platform window.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn insert_window_control_hitbox(&mut self, area: WindowControlArea, hitbox: Hitbox) {
        self.invalidator.debug_assert_paint();
        self.next_frame.window_control_hitboxes.push((area, hitbox));
    }

    /// Sets the key context for the current element. This context will be used to translate
    /// keybindings into actions.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn set_key_context(&mut self, context: KeyContext) {
        self.invalidator.debug_assert_paint();
        self.next_frame.dispatch_tree.set_key_context(context);
    }

    /// Sets the focus handle for the current element. This handle will be used to manage focus state
    /// and keyboard event dispatch for the element.
    ///
    /// This method should only be called as part of the prepaint phase of element drawing.
    pub fn set_focus_handle(&mut self, focus_handle: &FocusHandle, _: &App) {
        self.invalidator.debug_assert_prepaint();
        if focus_handle.is_focused(self) {
            self.next_frame.focus = Some(focus_handle.id);
        }
        self.next_frame.dispatch_tree.set_focus_id(focus_handle.id);
    }

    /// Sets the view id for the current element, which will be used to manage view caching.
    ///
    /// This method should only be called as part of element prepaint. We plan on removing this
    /// method eventually when we solve some issues that require us to construct editor elements
    /// directly instead of always using editors via views.
    pub fn set_view_id(&mut self, view_id: EntityId) {
        self.invalidator.debug_assert_prepaint();
        self.next_frame.dispatch_tree.set_view_id(view_id);
    }

    /// Get the entity ID for the currently rendering view
    pub fn current_view(&self) -> EntityId {
        self.invalidator.debug_assert_paint_or_prepaint();
        self.rendered_entity_stack.last().copied().unwrap()
    }

    #[inline]
    pub(crate) fn with_rendered_view<R>(
        &mut self,
        id: EntityId,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.rendered_entity_stack.push(id);
        let result = f(self);
        self.rendered_entity_stack.pop();
        result
    }

    /// Executes the provided function with the specified image cache.
    pub fn with_image_cache<F, R>(&mut self, image_cache: Option<AnyImageCache>, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        if let Some(image_cache) = image_cache {
            self.image_cache_stack.push(image_cache);
            let result = f(self);
            self.image_cache_stack.pop();
            result
        } else {
            f(self)
        }
    }

    /// Sets an input handler, such as [`ElementInputHandler`][element_input_handler], which interfaces with the
    /// platform to receive textual input with proper integration with concerns such
    /// as IME interactions. This handler will be active for the upcoming frame until the following frame is
    /// rendered.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    ///
    /// [element_input_handler]: crate::ElementInputHandler
    pub fn handle_input(
        &mut self,
        focus_handle: &FocusHandle,
        input_handler: impl InputHandler,
        cx: &App,
    ) {
        self.invalidator.debug_assert_paint();

        if focus_handle.is_focused(self) {
            let cx = self.to_async(cx);
            self.next_frame.input_handlers.push(Some(
                PlatformInputHandler::new(cx, Box::new(input_handler)).with_focus(focus_handle.id),
            ));
        }
    }

    /// Notifies native text services that the focused component's text changed.
    ///
    /// Text components should call this after application-driven edits, in addition
    /// to notifying GPUI to redraw. Unfocused or unregistered components are ignored.
    pub fn notify_text_input_changed(&self, focus_handle: &FocusHandle) {
        if self.focused_text_input == Some(focus_handle.id) && focus_handle.is_focused(self) {
            self.platform_window
                .text_input_state_changed(TextInputStateChange::ContentChanged);
        }
    }

    /// Notifies native text services that the focused component's selection changed.
    ///
    /// Text components should call this after application-driven selection changes,
    /// in addition to notifying GPUI to redraw.
    pub fn notify_text_selection_changed(&self, focus_handle: &FocusHandle) {
        if self.focused_text_input == Some(focus_handle.id) && focus_handle.is_focused(self) {
            self.platform_window
                .text_input_state_changed(TextInputStateChange::SelectionChanged);
        }
    }

    /// Forwards the focused input handler's [`TextInputConfiguration`] to the
    /// platform window when it differs from the last forwarded value. With no
    /// input handler the default configuration applies, so a field's
    /// preferences don't outlive its focus.
    fn apply_text_input_configuration(&mut self, cx: &mut App) {
        let configuration = match self.platform_window.take_input_handler() {
            Some(mut input_handler) => {
                let configuration = input_handler.text_input_configuration(self, cx);
                self.platform_window.set_input_handler(input_handler);
                configuration
            }
            None => TextInputConfiguration::default(),
        };
        if self.last_text_input_configuration.as_ref() != Some(&configuration) {
            self.platform_window
                .set_text_input_configuration(configuration.clone());
            self.last_text_input_configuration = Some(configuration);
        }
    }

    /// Register a mouse event listener on the window for the next frame. The type of event
    /// is determined by the first parameter of the given listener. When the next frame is rendered
    /// the listener will be cleared.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_mouse_event<Event: MouseEvent>(
        &mut self,
        mut listener: impl FnMut(&Event, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        self.next_frame.mouse_listeners.push(Some(Box::new(
            move |event: &dyn Any, phase: DispatchPhase, window: &mut Window, cx: &mut App| {
                if let Some(event) = event.downcast_ref() {
                    listener(event, phase, window, cx)
                }
            },
        )));
    }

    /// Register a key event listener on this node for the next frame. The type of event
    /// is determined by the first parameter of the given listener. When the next frame is rendered
    /// the listener will be cleared.
    ///
    /// This is a fairly low-level method, so prefer using event handlers on elements unless you have
    /// a specific need to register a listener yourself.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_key_event<Event: KeyEvent>(
        &mut self,
        listener: impl Fn(&Event, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        self.next_frame.dispatch_tree.on_key_event(Rc::new(
            move |event: &dyn Any, phase, window: &mut Window, cx: &mut App| {
                if let Some(event) = event.downcast_ref::<Event>() {
                    listener(event, phase, window, cx)
                }
            },
        ));
    }

    /// Register a modifiers changed event listener on the window for the next frame.
    ///
    /// This is a fairly low-level method, so prefer using event handlers on elements unless you have
    /// a specific need to register a global listener.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_modifiers_changed(
        &mut self,
        listener: impl Fn(&ModifiersChangedEvent, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        self.next_frame.dispatch_tree.on_modifiers_changed(Rc::new(
            move |event: &ModifiersChangedEvent, window: &mut Window, cx: &mut App| {
                listener(event, window, cx)
            },
        ));
    }

    /// Register a listener to be called when the given focus handle or one of its descendants receives focus.
    /// This does not fire if the given focus handle - or one of its descendants - was previously focused.
    /// Returns a subscription and persists until the subscription is dropped.
    pub fn on_focus_in(
        &mut self,
        handle: &FocusHandle,
        cx: &mut App,
        mut listener: impl FnMut(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        let focus_id = handle.id;
        let (subscription, activate) =
            self.new_focus_listener(Box::new(move |event, window, cx| {
                if event.is_focus_in(focus_id) {
                    listener(window, cx);
                }
                true
            }));
        cx.defer(move |_| activate());
        subscription
    }

    /// Register a listener to be called when the given focus handle or one of its descendants loses focus.
    /// Returns a subscription and persists until the subscription is dropped.
    pub fn on_focus_out(
        &mut self,
        handle: &FocusHandle,
        cx: &mut App,
        mut listener: impl FnMut(FocusOutEvent, &mut Window, &mut App) + 'static,
    ) -> Subscription {
        let focus_id = handle.id;
        let (subscription, activate) =
            self.new_focus_listener(Box::new(move |event, window, cx| {
                if let Some(blurred_id) = event.previous_focus_path.last().copied()
                    && event.is_focus_out(focus_id)
                {
                    let event = FocusOutEvent {
                        blurred: WeakFocusHandle {
                            id: blurred_id,
                            handles: Arc::downgrade(&cx.focus_handles),
                        },
                    };
                    listener(event, window, cx)
                }
                true
            }));
        cx.defer(move |_| activate());
        subscription
    }

    fn reset_cursor_style(&self, cx: &mut App) {
        if self.is_window_hovered() {
            // A drag can start before the next paint records its cursor in the frame.
            let style = cx
                .active_drag_cursor_style()
                .or_else(|| self.rendered_frame.cursor_style(self))
                .unwrap_or(CursorStyle::Arrow);
            self.platform_window
                .set_cursor_style(style, cx.platform.as_ref());
        }
    }

    /// Dispatch a given keystroke as though the user had typed it.
    /// You can create a keystroke with Keystroke::parse("").
    pub fn dispatch_keystroke(&mut self, keystroke: Keystroke, cx: &mut App) -> bool {
        let keystroke = keystroke.with_simulated_ime();
        let result = self.dispatch_event(
            PlatformInput::KeyDown(KeyDownEvent {
                native: None,
                keystroke: keystroke.clone(),
                is_held: false,
                prefer_character_input: false,
            }),
            cx,
        );
        if !result.propagate {
            return true;
        }

        if let Some(input) = keystroke.key_char
            && let Some(mut input_handler) = self.platform_window.take_input_handler()
        {
            input_handler.dispatch_input(&input, self, cx);
            self.platform_window.set_input_handler(input_handler);
            return true;
        }

        false
    }

    /// Return a key binding string for an action, to display in the UI. Uses the highest precedence
    /// binding for the action (last binding added to the keymap).
    pub fn keystroke_text_for(&self, action: &dyn Action, cx: &App) -> String {
        self.highest_precedence_binding_for_action(action)
            .map(|binding| {
                binding
                    .keystrokes()
                    .iter()
                    .map(|keystroke| keystroke.display(cx.platform_info().os).to_string())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_else(|| action.name().to_string())
    }

    /// Installs a modal input interceptor. Return true to consume the event
    /// before normal dispatch. Passing None restores the ordinary input path.
    /// The callback may remove itself. No callback runs while it is absent.
    pub fn set_input_interceptor(
        &mut self,
        interceptor: Option<Rc<dyn Fn(&PlatformInput, &mut Window, &mut App) -> bool>>,
    ) {
        self.input_interceptor = interceptor;
    }

    /// Install a synchronous native drag destination for this window.
    pub fn set_external_drop_handler(
        &mut self,
        handler: fn(
            &FileDropEvent,
            &crate::DragOffer,
            &mut Window,
            &mut App,
        ) -> crate::DropOperation,
    ) {
        self.external_drop = Some(handler);
    }

    /// Dispatch a mouse, keyboard, or touch event on the window.
    #[profiling::function]
    pub fn dispatch_event(&mut self, event: PlatformInput, cx: &mut App) -> DispatchEventResult {
        let (event, offer) = match event {
            PlatformInput::ExternalDrop(event, offer) => {
                (PlatformInput::FileDrop(event), Some(offer))
            }
            other => (other, None),
        };
        let event = match event {
            PlatformInput::Pen(pen) => {
                let (mouse, pen) = pen.into_mouse();
                self.vn_pen = Some(pen);
                mouse
            }
            PlatformInput::MouseMove(_)
            | PlatformInput::MouseDown(_)
            | PlatformInput::MouseUp(_)
            | PlatformInput::MousePressure(_)
            | PlatformInput::Scroll(_) => {
                self.vn_pen = None;
                event
            }
            event => event,
        };
        if let PlatformInput::Touch(touch) = &event
            && let Some(handler) = self.vn_touch_handler.clone()
            && handler(touch, self, cx)
        {
            return DispatchEventResult {
                propagate: false,
                default_prevented: false,
                drop_operation: None,
            };
        }
        // A modal tool consumes the complete gesture before focus, native widgets,
        // click tracking and application listeners can observe it. Cloning the
        // Rc permits the interceptor to remove itself while handling an event.
        if let Some(intercept) = self.input_interceptor.clone() {
            if intercept(&event, self, cx) {
                return DispatchEventResult {
                    propagate: false,
                    default_prevented: true,
                    drop_operation: matches!(event, PlatformInput::FileDrop(_))
                        .then_some(crate::DropOperation::None),
                };
            }
        }
        if let (Some(handler), PlatformInput::FileDrop(drag)) = (self.external_drop, &event) {
            if matches!(drag, FileDropEvent::Ended) && cx.end_platform_drag(self.handle.window_id())
            {
                self.refresh();
            }
            self.pointer_inside = !matches!(drag, FileDropEvent::Exited | FileDropEvent::Ended);
            match drag {
                FileDropEvent::Entered { position, .. }
                | FileDropEvent::Pending { position }
                | FileDropEvent::Submit { position } => self.mouse_position = *position,
                FileDropEvent::Exited | FileDropEvent::Ended => {}
            }
            let offer = offer.unwrap_or_else(|| crate::DragOffer {
                modifiers: self.modifiers(),
                ..Default::default()
            });
            let wanted = handler(drag, &offer, self, cx);
            let op = if offer.allowed & wanted as u8 != 0 {
                wanted
            } else {
                crate::DropOperation::None
            };
            return DispatchEventResult {
                propagate: false,
                default_prevented: op != crate::DropOperation::None,
                drop_operation: Some(op),
            };
        }
        #[cfg(feature = "profiler")]
        self.window_profiler.begin_input(event.kind_name());
        let update_count_before = self.invalidator.update_count();
        // Focus-visible and hover suppression follow the last active input modality.
        let old_modality = self.last_input_modality;
        self.last_input_modality = match &event {
            PlatformInput::KeyDown(_) => InputModality::Keyboard,
            PlatformInput::MouseMove(_) | PlatformInput::MouseDown(_) => InputModality::Mouse,
            PlatformInput::Touch(_) => InputModality::Touch,
            _ => self.last_input_modality,
        };
        if self.last_input_modality != old_modality {
            self.refresh();
        }
        let was_inside = self.pointer_inside;
        let pointer_moved = matches!(event, PlatformInput::MouseMove(_));
        // vue-native fork: [`Window::pointer_inside`]. Exhaustive on purpose,
        // so a new kind of input has to say which side it is on. A leave
        // applies AFTER the event is dispatched, so the listeners that handle
        // it (a file drag's exit, say) still see the element the pointer left.
        let pointer_leaves = match &event {
            PlatformInput::MouseMove(_)
            | PlatformInput::MouseDown(_)
            | PlatformInput::MouseUp(_)
            | PlatformInput::MousePressure(_)
            | PlatformInput::Scroll(_)
            | PlatformInput::Pinch(_)
            | PlatformInput::LongPress(_)
            | PlatformInput::TouchDrag(_)
            | PlatformInput::BackGesture(_)
            | PlatformInput::Touch(_)
            | PlatformInput::Pen(_) => {
                self.pointer_inside = true;
                false
            }
            PlatformInput::FileDrop(FileDropEvent::Exited) | PlatformInput::MouseExited(_) => true,
            PlatformInput::FileDrop(_) | PlatformInput::ExternalDrop(..) => {
                self.pointer_inside = true;
                false
            }
            PlatformInput::KeyDown(_)
            | PlatformInput::KeyUp(_)
            | PlatformInput::ModifiersChanged(_) => false,
        };

        // Handlers may set this to false by calling `stop_propagation`.
        cx.propagate_event = true;
        // Handlers may set this to true by calling `prevent_default`.
        self.default_prevented = false;

        let event = self.vn_pin_to_pointer_lock(event);
        let event = match event {
            // Track the mouse position with our own state, since accessing the platform
            // API for the mouse position can only occur on the main thread.
            PlatformInput::MouseMove(mouse_move) => {
                self.mouse_position = mouse_move.position;
                self.modifiers = mouse_move.modifiers;
                PlatformInput::MouseMove(mouse_move)
            }
            PlatformInput::MouseDown(mouse_down) => {
                self.mouse_position = mouse_down.position;
                self.modifiers = mouse_down.modifiers;
                PlatformInput::MouseDown(mouse_down)
            }
            PlatformInput::MouseUp(mouse_up) => {
                self.mouse_position = mouse_up.position;
                self.modifiers = mouse_up.modifiers;
                PlatformInput::MouseUp(mouse_up)
            }
            PlatformInput::MousePressure(mouse_pressure) => {
                PlatformInput::MousePressure(mouse_pressure)
            }
            PlatformInput::MouseExited(mouse_exited) => {
                self.modifiers = mouse_exited.modifiers;
                PlatformInput::MouseExited(mouse_exited)
            }
            PlatformInput::ModifiersChanged(modifiers_changed) => {
                self.modifiers = modifiers_changed.modifiers;
                self.capslock = modifiers_changed.capslock;
                PlatformInput::ModifiersChanged(modifiers_changed)
            }
            PlatformInput::Scroll(scroll_wheel) => {
                self.mouse_position = scroll_wheel.position;
                self.modifiers = scroll_wheel.modifiers;
                PlatformInput::Scroll(scroll_wheel)
            }
            PlatformInput::Pinch(pinch) => {
                self.mouse_position = pinch.position;
                self.modifiers = pinch.modifiers;
                PlatformInput::Pinch(pinch)
            }
            // Translate dragging and dropping of external files from the operating system
            // to internal drag and drop events.
            PlatformInput::FileDrop(file_drop) => match file_drop {
                FileDropEvent::Entered { position, paths } => {
                    self.mouse_position = position;
                    let source_window = self.handle.window_id();
                    if !cx.restore_platform_drag(source_window) && cx.active_drag.is_none() {
                        cx.active_drag = Some(AnyDrag {
                            value: Arc::new(paths.clone()),
                            view: cx.new(|_| paths).into(),
                            cursor_offset: position,
                            cursor_style: None,
                            external_payload_source: None,
                        });
                    }
                    PlatformInput::MouseMove(MouseMoveEvent {
                        position,
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Modifiers::default(),
                    })
                }
                FileDropEvent::Pending { position } => {
                    self.mouse_position = position;
                    PlatformInput::MouseMove(MouseMoveEvent {
                        position,
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Modifiers::default(),
                    })
                }
                FileDropEvent::Submit { position } => {
                    cx.activate(true);
                    self.mouse_position = position;
                    PlatformInput::MouseUp(MouseUpEvent {
                        button: MouseButton::Left,
                        position,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                    })
                }
                FileDropEvent::Exited => {
                    if !cx.hand_restored_drag_to_platform(self.handle.window_id()) {
                        cx.active_drag.take();
                    }
                    self.refresh();
                    PlatformInput::FileDrop(FileDropEvent::Exited)
                }
                FileDropEvent::Ended => {
                    cx.end_platform_drag(self.handle.window_id());
                    self.refresh();
                    PlatformInput::FileDrop(FileDropEvent::Ended)
                }
            },
            PlatformInput::ExternalDrop(..) => unreachable!("normalized above"),
            PlatformInput::Touch(touch) => PlatformInput::Touch(touch),
            PlatformInput::Pen(pen) => PlatformInput::Pen(pen),
            PlatformInput::LongPress(long_press) => {
                self.mouse_position = if long_press.phase == crate::TouchPhase::Started {
                    long_press.start_position
                } else {
                    long_press.position
                };
                if long_press.phase == crate::TouchPhase::Started {
                    self.long_press_capture = None;
                }
                PlatformInput::LongPress(long_press)
            }
            PlatformInput::TouchDrag(touch_drag) => {
                self.mouse_position = touch_drag.start_position;
                PlatformInput::TouchDrag(touch_drag)
            }
            PlatformInput::BackGesture(back) => {
                self.mouse_position = back.start_position;
                PlatformInput::BackGesture(back)
            }
            PlatformInput::KeyDown(_) | PlatformInput::KeyUp(_) => event,
        };

        if let Some(any_mouse_event) = event.mouse_event() {
            let previous = self.vn_cancelling_press;
            self.vn_cancelling_press |=
                matches!(&event, PlatformInput::MouseUp(up) if up.click_count == 0);
            self.dispatch_mouse_event(any_mouse_event, cx);
            self.vn_cancelling_press = previous;
        } else if let Some(any_key_event) = event.keyboard_event() {
            self.dispatch_key_event(any_key_event, cx);
        } else if let Some(touch_event) = event.touch_event() {
            self.dispatch_touch_event(touch_event, cx);
        }
        if let PlatformInput::LongPress(long_press) = &event {
            match long_press.phase {
                crate::TouchPhase::Started if !self.default_prevented => {
                    self.long_press_capture = None;
                }
                crate::TouchPhase::Ended | crate::TouchPhase::Cancelled => {
                    self.long_press_capture = None;
                }
                crate::TouchPhase::Started | crate::TouchPhase::Moved => {}
            }
        }

        // Must run after the move is dispatched: the platform owns the gesture afterwards, so this
        // is the last chance for drag listeners to see the pointer leave and reset their state.
        self.promote_external_drag_to_platform(&event, cx);

        // vue-native fork: the leave, now that its listeners have run. The
        // frame that drops the hover styles is asked for here.
        if pointer_leaves && std::mem::replace(&mut self.pointer_inside, false) {
            self.refresh();
        }
        self.vn_effect_pointer
            .update(was_inside, self.pointer_inside, pointer_moved, cx);

        let caused_invalidation = self.invalidator.update_count() > update_count_before;
        if caused_invalidation {
            self.input_rate_tracker.borrow_mut().record_input();
        }
        #[cfg(feature = "profiler")]
        self.window_profiler.end_input(caused_invalidation);

        DispatchEventResult {
            propagate: cx.propagate_event,
            default_prevented: self.default_prevented,
            drop_operation: None,
        }
    }

    /// Whether the current button press has a native drag serial.
    pub fn can_start_document_drag(&self) -> bool {
        self.platform_window.can_start_document_drag()
    }

    /// Starts a desktop drag and reports its final negotiated operation.
    pub fn start_document_drag(
        &self,
        data: crate::PlatformDragData,
        done: Box<dyn FnOnce(crate::DropOperation)>,
    ) -> bool {
        self.platform_window.start_document_drag(data, done)
    }

    fn promote_external_drag_to_platform(&mut self, event: &PlatformInput, cx: &mut App) {
        let PlatformInput::MouseMove(mouse_move) = event else {
            return;
        };
        if mouse_move.pressed_button != Some(MouseButton::Left) {
            return;
        }
        let Some(drag) = cx.active_drag.as_mut() else {
            return;
        };
        if drag.external_payload_source.is_none()
            || (Bounds::new(Point::default(), self.viewport_size).contains(&mouse_move.position)
                && !self
                    .platform_window
                    .is_external_drag_point_covered(mouse_move.position))
            || !self.platform_window.can_start_external_drag()
        {
            return;
        }
        let payload_source = drag.external_payload_source.take().unwrap();
        let Some(payload) = payload_source(self, cx) else {
            return;
        };
        if self.platform_window.start_external_drag(&payload)
            && cx.hand_active_drag_to_platform(self.handle.window_id())
        {
            self.refresh();
        }
    }

    /// Whether recognized touch pans may use the platform's predicted touch
    /// positions ([`TouchEvent::predicted_position`]) to compensate for input
    /// latency. Defaults to true.
    pub fn touch_prediction_enabled(&self) -> bool {
        self.touch_prediction_enabled
    }

    /// Sets whether recognized touch pans may use the platform's predicted
    /// touch positions. Disabling drops [`TouchEvent::predicted_position`]
    /// before gesture recognition, so pans track only raw touch positions.
    pub fn set_touch_prediction_enabled(&mut self, enabled: bool) {
        self.touch_prediction_enabled = enabled;
    }

    /// Runs the portable gesture recognizer over a raw touch event and
    /// dispatches whatever it resolves (scroll steps, synthesized taps)
    /// through the ordinary mouse-event path.
    fn dispatch_touch_event(&mut self, event: &TouchEvent, cx: &mut App) {
        let mut event = event.clone();
        if !self.touch_prediction_enabled {
            event.predicted_position = None;
        }
        let recognized_gestures = self.touch_gestures.handle_event(&event);
        if event.phase == crate::TouchPhase::Started
            && let Some(touch_drag) = self.touch_gestures.offer_touch_drag(event.id)
        {
            self.dispatch_recognized_touch_gesture(touch_drag, cx);
        }
        if event.phase == crate::TouchPhase::Started
            && self.touch_gestures.pending_long_press().is_some()
        {
            self.long_press_capture = None;
        }
        let mut tapped = false;
        for gesture in recognized_gestures {
            tapped |= matches!(gesture, RecognizedTouchGesture::Tap { .. });
            self.dispatch_recognized_touch_gesture(gesture, cx);
        }
        if event.phase == crate::TouchPhase::Started {
            self.schedule_long_press_timer(cx);
        } else if self.touch_gestures.pending_long_press().is_none() {
            self.long_press_timer.take();
        }
        // The platform's touch-release handler may inspect the input handler
        // as soon as this dispatch returns (the web platform decides virtual
        // keyboard visibility there, inside the user gesture). Input handlers
        // are registered during draw, so draw now to make them reflect any
        // focus change the tap just caused.
        if tapped && self.invalidator.is_dirty() {
            self.draw(cx).clear(cx);
        }
        if self.touch_gestures.has_momentum() {
            self.schedule_touch_momentum_tick();
        }
    }

    fn dispatch_recognized_touch_gesture(&mut self, gesture: RecognizedTouchGesture, cx: &mut App) {
        match gesture {
            RecognizedTouchGesture::Scroll(scroll_wheel) => {
                self.mouse_position = scroll_wheel.position;
                cx.propagate_event = true;
                self.dispatch_mouse_event(&scroll_wheel, cx);
            }
            RecognizedTouchGesture::Tap { down, up } => {
                self.mouse_position = up.position;
                cx.propagate_event = true;
                self.dispatch_mouse_event(&down, cx);
                cx.propagate_event = true;
                self.dispatch_mouse_event(&up, cx);
            }
            RecognizedTouchGesture::TouchDrag(touch_drag) => {
                self.mouse_position = touch_drag.start_position;
                cx.propagate_event = true;
                self.default_prevented = false;
                let started = touch_drag.phase == crate::TouchPhase::Started;
                self.dispatch_mouse_event(&touch_drag, cx);
                if started {
                    self.touch_gestures
                        .resolve_touch_drag(self.default_prevented);
                }
            }
            RecognizedTouchGesture::LongPress(long_press) => {
                self.mouse_position = if long_press.phase == crate::TouchPhase::Started {
                    long_press.start_position
                } else {
                    long_press.position
                };
                cx.propagate_event = true;
                self.default_prevented = false;
                let started = long_press.phase == crate::TouchPhase::Started;
                let ended = matches!(
                    long_press.phase,
                    crate::TouchPhase::Ended | crate::TouchPhase::Cancelled
                );
                self.dispatch_mouse_event(&long_press, cx);
                if started {
                    let claimed = self.default_prevented;
                    self.touch_gestures.resolve_long_press(claimed);
                    if !claimed {
                        self.long_press_capture = None;
                    }
                }
                if ended {
                    self.long_press_capture = None;
                }
            }
        }
    }

    fn schedule_long_press_timer(&mut self, cx: &mut App) {
        self.long_press_timer.take();
        let Some((touch_id, duration)) = self.touch_gestures.pending_long_press() else {
            return;
        };
        self.long_press_timer = Some(self.spawn(cx, async move |cx| {
            cx.background_executor.timer(duration).await;
            cx.update(move |window, cx| {
                window.long_press_timer.take();
                if let Some(gesture) = window.touch_gestures.offer_long_press(touch_id) {
                    window.dispatch_recognized_touch_gesture(gesture, cx);
                }
            })
            .with_context(|| {
                format!(
                    "handling long-press timer for window {:?}",
                    cx.window_handle().window_id()
                )
            })
            .log_err();
        }));
    }

    fn schedule_touch_momentum_tick(&mut self) {
        self.on_next_frame(|window, cx| {
            if let Some(gesture) = window.touch_gestures.tick_momentum() {
                window.dispatch_recognized_touch_gesture(gesture, cx);
            }
            if window.touch_gestures.has_momentum() {
                window.schedule_touch_momentum_tick();
            }
        });
    }

    fn dispatch_mouse_event(&mut self, event: &dyn Any, cx: &mut App) {
        self.mouse_hit_test = self
            .rendered_frame
            .hit_test(self.mouse_position(), self.scale_factor);

        // vue-native fork: the embedder narrows a press, a release or a wheel
        // to the hitboxes it is FOR, before anyone hears it.
        if let Some(refiner) = self.vn_hit_refiner.clone() {
            let kind = if event.is::<crate::MouseDownEvent>() {
                Some(VnHitKind::Down)
            } else if event.is::<MouseUpEvent>() {
                Some(VnHitKind::Up)
            } else if event.is::<crate::ScrollEvent>() {
                Some(VnHitKind::Scroll)
            } else {
                None
            };
            if let Some(kind) = kind {
                let position = self.mouse_position();
                refiner(kind, position, self, cx);
            }
        }
        // vue-native fork: a cancelled press is released over nothing; the refiner still saw it,
        // for its own bookkeeping.
        if self.vn_cancelling_press {
            self.mouse_hit_test = HitTest::default();
        }

        #[cfg(any(feature = "inspector", debug_assertions))]
        if self.is_inspector_picking(cx) {
            self.reset_cursor_style(cx);
            self.handle_inspector_mouse_event(event, cx);
            // When inspector is picking, all other mouse handling is skipped.
            return;
        }

        let mut mouse_listeners = mem::take(&mut self.rendered_frame.mouse_listeners);

        // Capture phase, events bubble from back to front. Handlers for this phase are used for
        // special purposes, such as detecting events outside of a given Bounds.
        for listener in &mut mouse_listeners {
            let listener = listener.as_mut().unwrap();
            listener(event, DispatchPhase::Capture, self, cx);
            if !cx.propagate_event {
                break;
            }
        }

        // Bubble phase, where most normal handlers do their work.
        if cx.propagate_event {
            for listener in mouse_listeners.iter_mut().rev() {
                let listener = listener.as_mut().unwrap();
                listener(event, DispatchPhase::Bubble, self, cx);
                if !cx.propagate_event {
                    break;
                }
            }
        }

        self.rendered_frame.mouse_listeners = mouse_listeners;

        if cx.has_active_drag() {
            if event.is::<MouseMoveEvent>() {
                // If this was a mouse move event, redraw the window so that the
                // active drag can follow the mouse cursor.
                self.refresh();
            } else if event.is::<MouseUpEvent>() {
                // If this was a mouse up event, cancel the active drag and redraw
                // the window.
                cx.active_drag = None;
                self.refresh();
            }
        }

        // Auto-release pointer capture on mouse up
        if event.is::<MouseUpEvent>() && self.captured_hitbox.is_some() {
            self.captured_hitbox = None;
        }

        // Runs after the listeners so that a drag they start takes effect in this event. Resolving
        // the cursor any earlier would briefly select whatever is under the pointer instead.
        self.reset_cursor_style(cx);
    }

    // If modifiers are not excessive (e.g. AltGr), and the input handler is accepting text input,
    // we prefer the text input over bindings.
    fn input_preference(&mut self, event: &dyn Any, cx: &mut App) -> InputPreference {
        let prefer_character_input = event
            .downcast_ref::<KeyDownEvent>()
            .is_some_and(|key_down_event| key_down_event.prefer_character_input);
        if !prefer_character_input {
            return InputPreference::KeyBindings;
        }
        let Some(mut input_handler) = self.platform_window.take_input_handler() else {
            return InputPreference::KeyBindings;
        };
        let accepts_text_input = input_handler.accepts_text_input(self, cx);
        self.platform_window.set_input_handler(input_handler);
        if accepts_text_input {
            InputPreference::CharacterInput
        } else {
            InputPreference::KeyBindings
        }
    }

    fn dispatch_key_event(&mut self, event: &dyn Any, cx: &mut App) {
        if self.invalidator.is_dirty() {
            self.draw(cx).clear(cx);
        }
        // vue-native fork: `Window::vn_key_event_seq`.
        self.vn_key_event_seq = self.vn_key_event_seq.wrapping_add(1);

        let node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let dispatch_path = self.rendered_frame.dispatch_tree.dispatch_path(node_id);

        let mut keystroke: Option<Keystroke> = None;
        let physical_modifier = event.downcast_ref::<KeyDownEvent>().is_some_and(|e| {
            e.native.is_some()
                && matches!(
                    e.keystroke.key.as_str(),
                    "Shift"
                        | "Control"
                        | "Alt"
                        | "AltGraph"
                        | "Meta"
                        | "Fn"
                        | "CapsLock"
                        | "NumLock"
                        | "ScrollLock"
                )
        });

        if let Some(event) = event.downcast_ref::<ModifiersChangedEvent>() {
            if event.modifiers.number_of_modifiers() == 0
                && self.pending_modifier.modifiers.number_of_modifiers() == 1
                && !self.pending_modifier.saw_other_input
            {
                let key = match self.pending_modifier.modifiers {
                    modifiers if modifiers.shift => Some("shift"),
                    modifiers if modifiers.control => Some("control"),
                    modifiers if modifiers.alt => Some("alt"),
                    modifiers if modifiers.platform => Some("platform"),
                    modifiers if modifiers.function => Some("function"),
                    _ => None,
                };
                if let Some(key) = key {
                    keystroke = Some(Keystroke {
                        key: key.to_string(),
                        key_char: None,
                        modifiers: Modifiers::default(),
                    });
                }
            }

            if self.pending_modifier.modifiers.number_of_modifiers() == 0
                && event.modifiers.number_of_modifiers() == 1
            {
                self.pending_modifier.saw_other_input = false
            } else if event.modifiers.number_of_modifiers() > 1 {
                self.pending_modifier.saw_other_input = true
            }
            self.pending_modifier.modifiers = event.modifiers
        } else if let Some(key_down_event) = event.downcast_ref::<KeyDownEvent>() {
            self.pending_modifier.saw_other_input |= !physical_modifier;
            keystroke = Some(key_down_event.keystroke.clone());
            if key_down_event.keystroke.key_char.is_some()
                && matches!(
                    cx.cursor_hide_mode,
                    CursorHideMode::OnTyping | CursorHideMode::OnTypingAndAction
                )
            {
                cx.platform.hide_cursor_until_mouse_moves();
            }
        }

        let Some(keystroke) = keystroke else {
            self.finish_dispatch_key_event(
                event,
                None,
                InputPreference::KeyBindings,
                dispatch_path,
                self.context_stack(),
                cx,
            );
            return;
        };

        let input_preference = self.input_preference(event, cx);

        cx.propagate_event = true;
        self.dispatch_keystroke_interceptors(
            &keystroke,
            event.downcast_ref::<KeyDownEvent>(),
            input_preference,
            self.context_stack(),
            cx,
        );
        if !cx.propagate_event {
            self.finish_dispatch_key_event(
                event,
                Some(&keystroke),
                input_preference,
                dispatch_path,
                self.context_stack(),
                cx,
            );
            return;
        }

        if physical_modifier {
            self.dispatch_key_down_up_event(event, &dispatch_path, cx);
            return;
        }
        let mut currently_pending = self.pending_input.take().unwrap_or_default();
        if currently_pending.focus.is_some() && currently_pending.focus != self.focus {
            currently_pending = PendingInput::default();
        }

        let match_result = self.rendered_frame.dispatch_tree.dispatch_key(
            currently_pending.keystrokes,
            keystroke.clone(),
            &dispatch_path,
        );

        if !match_result.to_replay.is_empty() {
            self.replay_pending_input(
                match_result.to_replay,
                &mut currently_pending.key_events,
                cx,
            );
            cx.propagate_event = true;
        }

        if !match_result.pending.is_empty() {
            let previous_timeout = currently_pending.timeout.take();
            currently_pending.keystrokes = match_result.pending;
            currently_pending
                .key_events
                .push(event.downcast_ref::<KeyDownEvent>().cloned());
            currently_pending.focus = self.focus;

            let text_input_requires_timeout = event
                .downcast_ref::<KeyDownEvent>()
                .filter(|key_down| key_down.keystroke.key_char.is_some())
                .and_then(|_| self.platform_window.take_input_handler())
                .map_or(false, |mut input_handler| {
                    let accepts = input_handler.accepts_text_input(self, cx);
                    self.platform_window.set_input_handler(input_handler);
                    accepts
                });

            let standalone_modifier = matches!(currently_pending.keystrokes.as_slice(), [keystroke] if keystroke.is_modifier_key());
            let needs_timeout = previous_timeout.is_some()
                || match_result.pending_has_binding
                || text_input_requires_timeout
                || standalone_modifier;
            currently_pending.timeout = if needs_timeout {
                match previous_timeout {
                    Some(mut timeout) if timeout.is_paused() => {
                        timeout.reset_duration(PENDING_INPUT_TIMEOUT);
                        Some(timeout)
                    }
                    previous_timeout => {
                        drop(previous_timeout);
                        Some(self.new_pending_input_timeout(PENDING_INPUT_TIMEOUT, cx))
                    }
                }
            } else {
                None
            };
            self.pending_input = Some(currently_pending);
            self.pending_input_changed(cx);
            cx.propagate_event = false;
            return;
        }

        // Interceptors or replayed actions may have changed whether the input handler accepts text.
        let input_preference = self.input_preference(event, cx);
        if input_preference == InputPreference::KeyBindings {
            for binding in match_result.bindings {
                self.dispatch_action_on_node(node_id, binding.action.as_ref(), cx);
                if !cx.propagate_event {
                    self.dispatch_keystroke_observers(
                        &keystroke,
                        input_preference,
                        Some(binding.action.as_ref()),
                        match_result.context_stack,
                        cx,
                    );
                    self.pending_input_changed(cx);
                    return;
                }
            }
        }

        self.finish_dispatch_key_event(
            event,
            Some(&keystroke),
            input_preference,
            dispatch_path,
            match_result.context_stack,
            cx,
        );
        self.pending_input_changed(cx);
    }

    fn new_pending_input_timeout(&self, duration: Duration, cx: &App) -> PendingInputTimeout {
        let (started_at, task) = self.start_pending_input_timeout(duration, cx);
        PendingInputTimeout {
            duration,
            remaining: duration,
            state: PendingInputTimeoutState::Running { started_at, task },
        }
    }

    fn start_pending_input_timeout(&self, remaining: Duration, cx: &App) -> (Instant, Task<()>) {
        let started_at = cx.background_executor().now();
        let task = self.spawn(cx, async move |cx| {
            cx.background_executor.timer(remaining).await;
            cx.update(move |window, cx| window.flush_pending_input(cx))
                .with_context(|| {
                    format!(
                        "handling pending input timeout for window {:?}",
                        cx.window_handle().window_id()
                    )
                })
                .log_err();
        });
        (started_at, task)
    }

    /// Ends a pending multi-key binding as its timeout does, dispatching what
    /// the keys pressed so far are bound to on their own.
    fn flush_pending_input(&mut self, cx: &mut App) {
        let Some(mut currently_pending) = self
            .pending_input
            .take()
            .filter(|pending| pending.focus == self.focus)
        else {
            return;
        };

        let node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let dispatch_path = self.rendered_frame.dispatch_tree.dispatch_path(node_id);

        let to_replay = self
            .rendered_frame
            .dispatch_tree
            .flush_dispatch(currently_pending.keystrokes, &dispatch_path);

        self.pending_input_changed(cx);
        self.replay_pending_input(to_replay, &mut currently_pending.key_events, cx)
    }

    fn finish_dispatch_key_event(
        &mut self,
        event: &dyn Any,
        recognized_keystroke: Option<&Keystroke>,
        input_preference: InputPreference,
        dispatch_path: SmallVec<[DispatchNodeId; 32]>,
        context_stack: Vec<KeyContext>,
        cx: &mut App,
    ) {
        self.dispatch_key_down_up_event(event, &dispatch_path, cx);
        if !cx.propagate_event {
            return;
        }

        self.dispatch_modifiers_changed_event(event, &dispatch_path, cx);
        if !cx.propagate_event {
            return;
        }

        if let Some(keystroke) = recognized_keystroke {
            self.dispatch_keystroke_observers(keystroke, input_preference, None, context_stack, cx);
        }
    }

    pub(crate) fn pending_input_changed(&mut self, cx: &mut App) {
        self.pending_input_observers
            .clone()
            .retain(|callback| callback(self, cx));
    }

    fn defer_pending_input_changed(&self, cx: &mut App) {
        // Avoid re-entrant entity updates by deferring observer notifications to the end of the
        // current effect cycle, and only for this window.
        let window_handle = self.handle;
        cx.defer(move |cx| {
            window_handle
                .update(cx, |_, window, cx| {
                    window.pending_input_changed(cx);
                })
                .ok();
        });
    }

    fn dispatch_key_down_up_event(
        &mut self,
        event: &dyn Any,
        dispatch_path: &SmallVec<[DispatchNodeId; 32]>,
        cx: &mut App,
    ) {
        // Capture phase
        for node_id in dispatch_path {
            let node = self.rendered_frame.dispatch_tree.node(*node_id);

            for key_listener in node.key_listeners.clone() {
                key_listener(event, DispatchPhase::Capture, self, cx);
                if !cx.propagate_event {
                    return;
                }
            }
        }

        // Bubble phase
        for node_id in dispatch_path.iter().rev() {
            // Handle low level key events
            let node = self.rendered_frame.dispatch_tree.node(*node_id);
            for key_listener in node.key_listeners.clone() {
                key_listener(event, DispatchPhase::Bubble, self, cx);
                if !cx.propagate_event {
                    return;
                }
            }
        }
    }

    fn dispatch_modifiers_changed_event(
        &mut self,
        event: &dyn Any,
        dispatch_path: &SmallVec<[DispatchNodeId; 32]>,
        cx: &mut App,
    ) {
        let Some(event) = event.downcast_ref::<ModifiersChangedEvent>() else {
            return;
        };
        for node_id in dispatch_path.iter().rev() {
            let node = self.rendered_frame.dispatch_tree.node(*node_id);
            for listener in node.modifiers_changed_listeners.clone() {
                listener(event, self, cx);
                if !cx.propagate_event {
                    return;
                }
            }
        }
    }

    /// Determine whether a potential multi-stroke key binding is in progress on this window.
    pub fn has_pending_keystrokes(&self) -> bool {
        self.pending_input().is_some()
    }

    #[cfg(test)]
    pub(crate) fn pending_input_is_none(&self) -> bool {
        self.pending_input.is_none()
    }

    pub(crate) fn clear_pending_keystrokes(&mut self, cx: &mut App) {
        if self.pending_input.take().is_some() {
            self.defer_pending_input_changed(cx);
        }
    }

    /// Returns pending input that can still complete a multi-stroke key binding. Input left over
    /// from a previous focus can never complete one.
    pub fn pending_input(&self) -> Option<PendingInputStatus<'_>> {
        self.pending_input
            .as_ref()
            .filter(|pending_input| pending_input.focus == self.focus)
            .map(|pending_input| PendingInputStatus {
                keystrokes: pending_input.keystrokes.as_slice(),
                timeout: pending_input
                    .timeout
                    .as_ref()
                    .map(PendingInputTimeout::status),
            })
    }

    /// Pauses or resumes the current pending input timeout on behalf of `owner`.
    ///
    /// A paused timeout resumes automatically if `owner` is released. Returns whether the timeout
    /// state changed. A timeout paused by one owner cannot be resumed by another.
    pub fn set_pending_input_timeout_paused<T: 'static>(
        &mut self,
        owner: &Entity<T>,
        paused: bool,
        cx: &mut App,
    ) -> bool {
        let owner_id = owner.entity_id();
        if !paused {
            return self.resume_pending_input_timeout(owner_id, cx);
        }

        let timeout = self
            .pending_input
            .as_ref()
            .filter(|pending_input| pending_input.focus == self.focus)
            .and_then(|pending_input| pending_input.timeout.as_ref());
        let Some(timeout) = timeout else {
            return false;
        };
        if timeout.is_paused() {
            return false;
        }

        let release_subscription = self.observe_release(owner, cx, move |_, window, cx| {
            window.resume_pending_input_timeout(owner_id, cx);
        });
        let now = cx.background_executor().now();
        let changed = self
            .pending_input
            .as_mut()
            .filter(|pending_input| pending_input.focus == self.focus)
            .and_then(|pending_input| pending_input.timeout.as_mut())
            .is_some_and(|timeout| {
                timeout.pause(
                    PendingInputTimeoutPause {
                        owner_id,
                        _release_subscription: release_subscription,
                    },
                    now,
                )
            });

        if changed {
            self.defer_pending_input_changed(cx);
        }
        changed
    }

    fn resume_pending_input_timeout(&mut self, owner_id: EntityId, cx: &mut App) -> bool {
        let Some(remaining) = self
            .pending_input
            .as_ref()
            .and_then(|pending_input| pending_input.timeout.as_ref())
            .filter(|timeout| timeout.pause_owner_id() == Some(owner_id))
            .map(|timeout| timeout.remaining)
        else {
            return false;
        };

        let (started_at, task) = self.start_pending_input_timeout(remaining, cx);
        let changed = self
            .pending_input
            .as_mut()
            .and_then(|pending_input| pending_input.timeout.as_mut())
            .is_some_and(|timeout| timeout.resume(owner_id, started_at, task));

        if changed {
            self.defer_pending_input_changed(cx);
        }
        changed
    }

    /// Returns the currently pending input keystrokes that might result in a multi-stroke key binding.
    pub fn pending_input_keystrokes(&self) -> Option<&[Keystroke]> {
        self.pending_input()
            .map(|pending_input| pending_input.keystrokes())
    }

    fn replay_pending_input(
        &mut self,
        replays: SmallVec<[Replay; 1]>,
        original: &mut SmallVec<[Option<KeyDownEvent>; 1]>,
        cx: &mut App,
    ) {
        let node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let dispatch_path = self.rendered_frame.dispatch_tree.dispatch_path(node_id);

        'replay: for replay in replays {
            let event = original
                .drain(..replay.consumed)
                .next_back()
                .flatten()
                .unwrap_or_else(|| KeyDownEvent {
                    native: None,
                    keystroke: replay.keystroke.clone(),
                    is_held: false,
                    prefer_character_input: true,
                });

            cx.propagate_event = true;
            for binding in replay.bindings {
                self.dispatch_action_on_node(node_id, binding.action.as_ref(), cx);
                if !cx.propagate_event {
                    self.dispatch_keystroke_observers(
                        &replay.keystroke,
                        InputPreference::KeyBindings,
                        Some(binding.action.as_ref()),
                        Vec::default(),
                        cx,
                    );
                    continue 'replay;
                }
            }

            self.dispatch_key_down_up_event(&event, &dispatch_path, cx);
            if !cx.propagate_event {
                continue 'replay;
            }
            if let Some(input) = replay.keystroke.key_char.as_ref().cloned()
                && let Some(mut input_handler) = self.platform_window.take_input_handler()
            {
                input_handler.dispatch_input(&input, self, cx);
                self.platform_window.set_input_handler(input_handler)
            }
        }
    }

    fn focus_node_id_in_rendered_frame(&self, focus_id: Option<FocusId>) -> DispatchNodeId {
        focus_id
            .and_then(|focus_id| {
                self.rendered_frame
                    .dispatch_tree
                    .focusable_node_id(focus_id)
            })
            .unwrap_or_else(|| self.rendered_frame.dispatch_tree.root_node_id())
    }

    fn dispatch_action_on_node(
        &mut self,
        node_id: DispatchNodeId,
        action: &dyn Action,
        cx: &mut App,
    ) {
        self.dispatch_action_on_node_inner(node_id, action, cx);

        if !cx.propagate_event
            && cx.cursor_hide_mode == CursorHideMode::OnTypingAndAction
            && self.last_input_was_keyboard()
        {
            cx.platform.hide_cursor_until_mouse_moves();
        }
    }

    fn dispatch_action_on_node_inner(
        &mut self,
        node_id: DispatchNodeId,
        action: &dyn Action,
        cx: &mut App,
    ) {
        let dispatch_path = self.rendered_frame.dispatch_tree.dispatch_path(node_id);

        // Capture phase for global actions.
        cx.propagate_event = true;
        if let Some(mut global_listeners) = cx
            .global_action_listeners
            .remove(&action.as_any().type_id())
        {
            for listener in &global_listeners {
                #[cfg(feature = "profiler")]
                self.window_profiler.begin_action_handler(action, cx);
                listener(action.as_any(), DispatchPhase::Capture, cx);
                #[cfg(feature = "profiler")]
                self.window_profiler.end_action_handler();
                if !cx.propagate_event {
                    break;
                }
            }

            global_listeners.extend(
                cx.global_action_listeners
                    .remove(&action.as_any().type_id())
                    .unwrap_or_default(),
            );

            cx.global_action_listeners
                .insert(action.as_any().type_id(), global_listeners);
        }

        if !cx.propagate_event {
            return;
        }

        // Capture phase for window actions.
        for node_id in &dispatch_path {
            let node = self.rendered_frame.dispatch_tree.node(*node_id);
            for DispatchActionListener {
                action_type,
                listener,
            } in node.action_listeners.clone()
            {
                let any_action = action.as_any();
                if action_type == any_action.type_id() {
                    #[cfg(feature = "profiler")]
                    self.window_profiler.begin_action_handler(action, cx);
                    listener(any_action, DispatchPhase::Capture, self, cx);
                    #[cfg(feature = "profiler")]
                    self.window_profiler.end_action_handler();

                    if !cx.propagate_event {
                        return;
                    }
                }
            }
        }

        // Bubble phase for window actions.
        for node_id in dispatch_path.iter().rev() {
            let node = self.rendered_frame.dispatch_tree.node(*node_id);
            for DispatchActionListener {
                action_type,
                listener,
            } in node.action_listeners.clone()
            {
                let any_action = action.as_any();
                if action_type == any_action.type_id() {
                    cx.propagate_event = false; // Actions stop propagation by default during the bubble phase
                    #[cfg(feature = "profiler")]
                    self.window_profiler.begin_action_handler(action, cx);
                    listener(any_action, DispatchPhase::Bubble, self, cx);
                    #[cfg(feature = "profiler")]
                    self.window_profiler.end_action_handler();

                    if !cx.propagate_event {
                        return;
                    }
                }
            }
        }

        // Bubble phase for global actions.
        if let Some(mut global_listeners) = cx
            .global_action_listeners
            .remove(&action.as_any().type_id())
        {
            for listener in global_listeners.iter().rev() {
                cx.propagate_event = false; // Actions stop propagation by default during the bubble phase

                #[cfg(feature = "profiler")]
                self.window_profiler.begin_action_handler(action, cx);
                listener(action.as_any(), DispatchPhase::Bubble, cx);
                #[cfg(feature = "profiler")]
                self.window_profiler.end_action_handler();
                if !cx.propagate_event {
                    break;
                }
            }

            global_listeners.extend(
                cx.global_action_listeners
                    .remove(&action.as_any().type_id())
                    .unwrap_or_default(),
            );

            cx.global_action_listeners
                .insert(action.as_any().type_id(), global_listeners);
        }
    }

    /// Register the given handler to be invoked whenever the global of the given type
    /// is updated.
    pub fn observe_global<G: Global>(
        &mut self,
        cx: &mut App,
        f: impl Fn(&mut Window, &mut App) + 'static,
    ) -> Subscription {
        let window_handle = self.handle;
        let (subscription, activate) = cx.global_observers.insert_pending(
            TypeId::of::<G>(),
            Box::new(move |cx| {
                window_handle
                    .update(cx, |_, window, cx| f(window, cx))
                    .is_ok()
            }),
        );
        cx.defer(move |_| activate());
        subscription
    }

    /// Focus the current window and bring it to the foreground at the platform level.
    pub fn activate_window(&self) {
        self.platform_window.activate();
    }

    /// Activate the window with a desktop-provided XDG activation token.
    #[cfg(target_os = "linux")]
    pub fn activate_window_with_token(&self, token: &str) {
        self.platform_window.activate_with_token(token);
    }

    /// Shows a previously hidden window, optionally requesting focus. Returns
    /// false if unsupported; otherwise `completed` reports the native result.
    pub fn show_window(
        &self,
        activate: bool,
        should_show: impl FnOnce() -> bool + 'static,
        completed: impl FnOnce(bool) + 'static,
    ) -> bool {
        self.platform_window
            .show_window(activate, Box::new(should_show), Box::new(completed))
    }

    /// Requests that the operating system draw attention to this window.
    pub fn request_attention(&self) {
        self.platform_window.request_attention();
    }

    /// Minimize the current window at the platform level.
    pub fn minimize_window(&self) {
        self.platform_window.minimize();
    }

    /// Toggle full screen status on the current window at the platform level.
    pub fn toggle_fullscreen(&self) {
        self.platform_window.toggle_fullscreen();
    }

    /// Toggle simple (borderless) fullscreen, where the window covers the entire
    /// screen including the menu bar and, on notched displays, the area around the
    /// notch. Unlike [`Window::toggle_fullscreen`], this does not move the window
    /// into its own Mission Control space. Only has an effect on macOS.
    pub fn toggle_simple_fullscreen(&self) {
        self.platform_window.toggle_simple_fullscreen();
    }

    /// Updates the IME panel position suggestions for languages like japanese, chinese.
    pub fn invalidate_character_coordinates(&self) {
        self.on_next_frame(|window, cx| {
            if let Some(mut input_handler) = window.platform_window.take_input_handler() {
                if let Some(bounds) = input_handler.selected_bounds(window, cx) {
                    window.platform_window.update_ime_position(bounds);
                }
                window.platform_window.set_input_handler(input_handler);
            }
        });
    }

    /// Present a platform dialog.
    /// The provided message will be presented, along with buttons for each answer.
    /// When a button is clicked, the returned Receiver will receive the index of the clicked button.
    pub fn prompt<T>(
        &mut self,
        level: PromptLevel,
        message: &str,
        detail: Option<&str>,
        answers: &[T],
        cx: &mut App,
    ) -> oneshot::Receiver<usize>
    where
        T: Clone + Into<PromptButton>,
    {
        let prompt_builder = cx.prompt_builder.take();
        let Some(prompt_builder) = prompt_builder else {
            unreachable!("Re-entrant window prompting is not supported by GPUI");
        };

        let answers = answers
            .iter()
            .map(|answer| answer.clone().into())
            .collect::<Vec<_>>();

        let receiver = match &prompt_builder {
            PromptBuilder::Default => self
                .platform_window
                .prompt(level, message, detail, &answers)
                .unwrap_or_else(|| {
                    self.build_custom_prompt(&prompt_builder, level, message, detail, &answers, cx)
                }),
            PromptBuilder::Custom(_) => {
                self.build_custom_prompt(&prompt_builder, level, message, detail, &answers, cx)
            }
        };

        cx.prompt_builder = Some(prompt_builder);

        receiver
    }

    fn build_custom_prompt(
        &mut self,
        prompt_builder: &PromptBuilder,
        level: PromptLevel,
        message: &str,
        detail: Option<&str>,
        answers: &[PromptButton],
        cx: &mut App,
    ) -> oneshot::Receiver<usize> {
        let (sender, receiver) = oneshot::channel();
        let handle = PromptHandle::new(sender);
        let handle = (prompt_builder)(level, message, detail, answers, handle, self, cx);
        self.prompt = Some(handle);
        receiver
    }

    /// Returns whether a prompt rendered by GPUI is currently active in this window.
    ///
    /// This is only true for prompts rendered in the window (see
    /// [`App::set_prompt_builder`]), not for platform-native prompt dialogs.
    pub fn has_active_prompt(&self) -> bool {
        self.prompt.is_some()
    }

    /// Returns the current context stack.
    pub fn context_stack(&self) -> Vec<KeyContext> {
        let node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        dispatch_tree
            .dispatch_path(node_id)
            .iter()
            .filter_map(move |&node_id| dispatch_tree.node(node_id).context.clone())
            .collect()
    }

    /// Returns all available actions for the focused element.
    pub fn available_actions(&self, cx: &App) -> Vec<Box<dyn Action>> {
        let node_id = self.focus_node_id_in_rendered_frame(self.focus);
        let mut actions = self.rendered_frame.dispatch_tree.available_actions(node_id);
        for action_type in cx.global_action_listeners.keys() {
            if let Err(ix) = actions.binary_search_by_key(action_type, |a| a.as_any().type_id()) {
                let action = cx.actions.build_action_type(action_type).ok();
                if let Some(action) = action {
                    actions.insert(ix, action);
                }
            }
        }
        actions
    }

    /// Returns key bindings that invoke an action on the currently focused element. Bindings are
    /// returned in the order they were added. For display, the last binding should take precedence.
    pub fn bindings_for_action(&self, action: &dyn Action) -> Vec<KeyBinding> {
        self.rendered_frame
            .dispatch_tree
            .bindings_for_action(action, &self.rendered_frame.dispatch_tree.context_stack)
    }

    /// Returns the highest precedence key binding that invokes an action on the currently focused
    /// element. This is more efficient than getting the last result of `bindings_for_action`.
    pub fn highest_precedence_binding_for_action(&self, action: &dyn Action) -> Option<KeyBinding> {
        self.rendered_frame
            .dispatch_tree
            .highest_precedence_binding_for_action(
                action,
                &self.rendered_frame.dispatch_tree.context_stack,
            )
    }

    /// Returns the key bindings for an action in a context.
    pub fn bindings_for_action_in_context(
        &self,
        action: &dyn Action,
        context: KeyContext,
    ) -> Vec<KeyBinding> {
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        dispatch_tree.bindings_for_action(action, &[context])
    }

    /// Returns the highest precedence key binding for an action in a context. This is more
    /// efficient than getting the last result of `bindings_for_action_in_context`.
    pub fn highest_precedence_binding_for_action_in_context(
        &self,
        action: &dyn Action,
        context: KeyContext,
    ) -> Option<KeyBinding> {
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        dispatch_tree.highest_precedence_binding_for_action(action, &[context])
    }

    /// Returns any bindings that would invoke an action on the given focus handle if it were
    /// focused. Bindings are returned in the order they were added. For display, the last binding
    /// should take precedence.
    pub fn bindings_for_action_in(
        &self,
        action: &dyn Action,
        focus_handle: &FocusHandle,
    ) -> Vec<KeyBinding> {
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        let Some(context_stack) = self.context_stack_for_focus_handle(focus_handle) else {
            return vec![];
        };
        dispatch_tree.bindings_for_action(action, &context_stack)
    }

    /// Returns the highest precedence key binding that would invoke an action on the given focus
    /// handle if it were focused. This is more efficient than getting the last result of
    /// `bindings_for_action_in`.
    pub fn highest_precedence_binding_for_action_in(
        &self,
        action: &dyn Action,
        focus_handle: &FocusHandle,
    ) -> Option<KeyBinding> {
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        let context_stack = self.context_stack_for_focus_handle(focus_handle)?;
        dispatch_tree.highest_precedence_binding_for_action(action, &context_stack)
    }

    /// Find the bindings that can follow the current input sequence for the current context stack.
    pub fn possible_bindings_for_input(&self, input: &[Keystroke]) -> Vec<KeyBinding> {
        self.rendered_frame
            .dispatch_tree
            .possible_next_bindings_for_input(input, &self.context_stack())
    }

    fn context_stack_for_focus_handle(
        &self,
        focus_handle: &FocusHandle,
    ) -> Option<Vec<KeyContext>> {
        let dispatch_tree = &self.rendered_frame.dispatch_tree;
        let node_id = dispatch_tree.focusable_node_id(focus_handle.id)?;
        let context_stack: Vec<_> = dispatch_tree
            .dispatch_path(node_id)
            .into_iter()
            .filter_map(|node_id| dispatch_tree.node(node_id).context.clone())
            .collect();
        Some(context_stack)
    }

    /// Returns a generic event listener that invokes the given listener with the view and context associated with the given view handle.
    pub fn listener_for<T: 'static, E>(
        &self,
        view: &Entity<T>,
        f: impl Fn(&mut T, &E, &mut Window, &mut Context<T>) + 'static,
    ) -> impl Fn(&E, &mut Window, &mut App) + 'static {
        let view = view.downgrade();
        move |e: &E, window: &mut Window, cx: &mut App| {
            view.update(cx, |view, cx| f(view, e, window, cx)).ok();
        }
    }

    /// Returns a generic handler that invokes the given handler with the view and context associated with the given view handle.
    pub fn handler_for<E: 'static, Callback: Fn(&mut E, &mut Window, &mut Context<E>) + 'static>(
        &self,
        entity: &Entity<E>,
        f: Callback,
    ) -> impl Fn(&mut Window, &mut App) + 'static {
        let entity = entity.downgrade();
        move |window: &mut Window, cx: &mut App| {
            entity.update(cx, |entity, cx| f(entity, window, cx)).ok();
        }
    }

    /// Register a callback that can interrupt the closing of the current window based the returned boolean.
    /// If the callback returns false, the window won't be closed.
    pub fn on_window_should_close(
        &self,
        cx: &App,
        f: impl Fn(&mut Window, &mut App) -> bool + 'static,
    ) {
        let mut cx = self.to_async(cx);
        self.platform_window.on_should_close(Box::new(move || {
            cx.update(|window, cx| f(window, cx)).unwrap_or(true)
        }))
    }

    /// Register an action listener on this node for the next frame. The type of action
    /// is determined by the first parameter of the given listener. When the next frame is rendered
    /// the listener will be cleared.
    ///
    /// This is a fairly low-level method, so prefer using action handlers on elements unless you have
    /// a specific need to register a listener yourself.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_action(
        &mut self,
        action_type: TypeId,
        listener: impl Fn(&dyn Any, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        self.next_frame
            .dispatch_tree
            .on_action(action_type, Rc::new(listener));
    }

    /// Register a capturing action listener on this node for the next frame if the condition is true.
    /// The type of action is determined by the first parameter of the given listener. When the next
    /// frame is rendered the listener will be cleared.
    ///
    /// This is a fairly low-level method, so prefer using action handlers on elements unless you have
    /// a specific need to register a listener yourself.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn on_action_when(
        &mut self,
        condition: bool,
        action_type: TypeId,
        listener: impl Fn(&dyn Any, DispatchPhase, &mut Window, &mut App) + 'static,
    ) {
        self.invalidator.debug_assert_paint();

        if condition {
            self.next_frame
                .dispatch_tree
                .on_action(action_type, Rc::new(listener));
        }
    }

    /// Read information about the GPU backing this window.
    /// Currently returns None on Mac and Windows.
    pub fn gpu_specs(&self) -> Option<GpuSpecs> {
        self.platform_window.gpu_specs()
    }

    /// Perform titlebar double-click action.
    /// This is macOS specific.
    pub fn titlebar_double_click(&self) {
        self.platform_window
            .titlebar_double_click(self.is_resizable, self.is_minimizable);
    }

    /// Gets the window's title at the platform level.
    /// This is macOS specific.
    pub fn window_title(&self) -> String {
        self.platform_window.get_title()
    }

    /// Returns a list of all tabbed windows and their titles.
    /// This is macOS specific.
    pub fn tabbed_windows(&self) -> Option<Vec<SystemWindowTab>> {
        self.platform_window.tabbed_windows()
    }

    /// Returns the tab bar visibility.
    /// This is macOS specific.
    pub fn tab_bar_visible(&self) -> bool {
        self.platform_window.tab_bar_visible()
    }

    /// Merges all open windows into a single tabbed window.
    /// This is macOS specific.
    pub fn merge_all_windows(&self) {
        self.platform_window.merge_all_windows()
    }

    /// Moves the tab to a new containing window.
    /// This is macOS specific.
    pub fn move_tab_to_new_window(&self) {
        self.platform_window.move_tab_to_new_window()
    }

    /// Shows or hides the window tab overview.
    /// This is macOS specific.
    pub fn toggle_window_tab_overview(&self) {
        self.platform_window.toggle_window_tab_overview()
    }

    /// Sets the tabbing identifier for the window.
    /// This is macOS specific.
    pub fn set_tabbing_identifier(&self, tabbing_identifier: Option<String>) {
        self.platform_window
            .set_tabbing_identifier(tabbing_identifier)
    }

    /// Request the OS to play an alert sound. On some platforms this is associated
    /// with the window, for others it's just a simple global function call.
    pub fn play_system_bell(&self) {
        self.platform_window.play_system_bell()
    }

    /// Returns whether accessibility support is enabled for this window.
    ///
    /// This is false when the app was created with [`crate::Application::new_inaccessible`].
    /// Unlike [`Self::is_a11y_active`], this does not depend on whether assistive
    /// technology is currently connected, so it can be used to gate subscriptions
    /// that are only needed for accessibility.
    pub fn is_a11y_enabled(&self) -> bool {
        self.a11y.is_enabled()
    }

    /// Returns whether accessibility features are active for this frame,
    /// i.e. whether assistive technology (such as a screen reader) is
    /// connected and an accessibility tree is being built.
    ///
    /// Use this to skip computing data during rendering that is only
    /// observable through the accessibility tree. When accessibility is
    /// activated, a redraw is forced, so gated work is recomputed before the
    /// next tree update is sent to the platform.
    ///
    /// See the [accessibility guide](crate::_accessibility) for an overview.
    pub fn is_a11y_active(&self) -> bool {
        self.a11y.is_active()
    }

    /// Debug representation of the last frame's accessibility information.
    pub fn debug_a11y_tree_json(&self) -> Option<String> {
        self.a11y.debug_tree_json()
    }

    /// Register a listener for an accessibility action on a specific node.
    /// The listener will be called when a screen reader requests the given
    /// action on the node identified by `node_id`.
    ///
    /// See the [accessibility guide](crate::_accessibility) for an overview.
    pub fn on_a11y_action(
        &mut self,
        node_id: accesskit::NodeId,
        action: accesskit::Action,
        listener: impl FnMut(Option<&accesskit::ActionData>, &mut Window, &mut App) + 'static,
    ) {
        self.a11y
            .action_listeners
            .entry(node_id)
            .or_default()
            .push((action, Box::new(listener)));
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn handle_a11y_action(&mut self, request: accesskit::ActionRequest, cx: &mut App) {
        // Take listeners out temporarily so the closures can borrow Window
        // mutably, then restore them afterward.
        if let Some(mut listeners) = self.a11y.action_listeners.remove(&request.target_node) {
            let extra_data = request.data.as_ref();
            let mut matched = false;
            for (action, listener) in &mut listeners {
                if *action == request.action {
                    listener(extra_data, self, cx);
                    matched = true;
                }
            }
            self.a11y
                .action_listeners
                .insert(request.target_node, listeners);
            if matched {
                return;
            }
        }

        // Fall back to built-in action handling.
        match request.action {
            accesskit::Action::Click => {
                if let Some(bounds) = self.a11y.node_bounds.get(&request.target_node).copied() {
                    let center = bounds.center();
                    let mouse_down = PlatformInput::MouseDown(crate::MouseDownEvent {
                        button: MouseButton::Left,
                        position: center,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                        first_mouse: false,
                    });
                    let mouse_up = PlatformInput::MouseUp(MouseUpEvent {
                        button: MouseButton::Left,
                        position: center,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                    });
                    self.dispatch_event(mouse_down, cx);
                    self.dispatch_event(mouse_up, cx);
                }
            }
            accesskit::Action::Focus => {
                if let Some(focus_id) = self.a11y.focus_ids.get(&request.target_node).copied()
                    && let Some(handle) = FocusHandle::for_id(focus_id, &cx.focus_handles)
                {
                    self.focus(&handle, cx);
                }
            }
            accesskit::Action::Blur => {
                self.blur(cx);
            }
            _ => {
                log::debug!(
                    "Unhandled a11y action: {:?} on {:?}",
                    request.action,
                    request.target_node
                );
            }
        }
    }

    /// Toggles the inspector mode on this window.
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub fn toggle_inspector(&mut self, cx: &mut App) {
        self.inspector = match self.inspector {
            None => Some(cx.new(|_| Inspector::new())),
            Some(_) => {
                self.rendered_frame.next_inspector_instance_ids = FxHashMap::default();
                self.rendered_frame.inspector_hitboxes = FxHashMap::default();
                self.next_frame.next_inspector_instance_ids = FxHashMap::default();
                self.next_frame.inspector_hitboxes = FxHashMap::default();
                None
            }
        };
        self.refresh();
    }

    /// Returns true if the window is in inspector mode.
    pub fn is_inspector_picking(&self, _cx: &App) -> bool {
        #[cfg(any(feature = "inspector", debug_assertions))]
        {
            if let Some(inspector) = &self.inspector {
                return inspector.read(_cx).is_picking();
            }
        }
        false
    }

    /// Executes the provided function with mutable access to an inspector state.
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub fn with_inspector_state<T: 'static, R>(
        &mut self,
        inspector_id: Option<&crate::InspectorElementId>,
        cx: &mut App,
        f: impl FnOnce(&mut Option<T>, &mut Self) -> R,
    ) -> Option<R> {
        let inspector_id = inspector_id?;
        let inspector = self.inspector.as_ref()?;
        if inspector.read(cx).active_element_id() != Some(inspector_id) {
            return None;
        }
        let inspector = inspector.clone();
        Some(inspector.update(cx, |inspector, _cx| {
            inspector.with_active_element_state(self, f)
        }))
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    pub(crate) fn inspector_enabled(&self) -> bool {
        self.inspector.is_some()
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    pub(crate) fn build_inspector_element_id(
        &mut self,
        path: crate::InspectorElementPath,
    ) -> crate::InspectorElementId {
        self.invalidator.debug_assert_paint_or_prepaint();
        let path = Rc::new(path);
        let next_instance_id = self
            .next_frame
            .next_inspector_instance_ids
            .entry(path.clone())
            .or_insert(0);
        let instance_id = *next_instance_id;
        *next_instance_id += 1;
        crate::InspectorElementId { path, instance_id }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn prepaint_inspector(&mut self, inspector_width: Pixels, cx: &mut App) -> Option<AnyElement> {
        if let Some(inspector) = self.inspector.take() {
            let mut inspector_element = AnyView::from(inspector.clone()).into_any_element();
            inspector_element.prepaint_as_root(
                point(self.viewport_size.width - inspector_width, px(0.0)),
                size(inspector_width, self.viewport_size.height).into(),
                self,
                cx,
            );
            self.inspector = Some(inspector);
            Some(inspector_element)
        } else {
            None
        }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn paint_inspector(&mut self, inspector_element: Option<AnyElement>, cx: &mut App) {
        if let Some(mut inspector_element) = inspector_element {
            inspector_element.paint(self, cx);
        };
    }

    /// Registers a hitbox that can be used for inspector picking mode, allowing users to select and
    /// inspect UI elements by clicking on them.
    #[cfg(any(feature = "inspector", debug_assertions))]
    pub fn insert_inspector_hitbox(
        &mut self,
        hitbox_id: HitboxId,
        inspector_id: Option<&crate::InspectorElementId>,
        cx: &App,
    ) {
        self.invalidator.debug_assert_paint_or_prepaint();
        if !self.is_inspector_picking(cx) {
            return;
        }
        if let Some(inspector_id) = inspector_id {
            self.next_frame
                .inspector_hitboxes
                .insert(hitbox_id, inspector_id.clone());
        }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn paint_inspector_hitbox(&mut self, cx: &App) {
        if let Some(inspector) = self.inspector.as_ref() {
            let inspector = inspector.read(cx);
            if let Some((hitbox_id, _)) = self.hovered_inspector_hitbox(inspector, &self.next_frame)
                && let Some(hitbox) = self
                    .next_frame
                    .hitboxes
                    .iter()
                    .find(|hitbox| hitbox.id == hitbox_id)
            {
                self.paint_quad(crate::fill(hitbox.bounds, crate::rgba(0x61afef4d)));
            }
        }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn handle_inspector_mouse_event(&mut self, event: &dyn Any, cx: &mut App) {
        let Some(inspector) = self.inspector.clone() else {
            return;
        };
        if event.downcast_ref::<MouseMoveEvent>().is_some() {
            inspector.update(cx, |inspector, _cx| {
                if let Some((_, inspector_id)) =
                    self.hovered_inspector_hitbox(inspector, &self.rendered_frame)
                {
                    inspector.hover(inspector_id, self);
                }
            });
        } else if event.downcast_ref::<crate::MouseDownEvent>().is_some() {
            inspector.update(cx, |inspector, _cx| {
                if let Some((_, inspector_id)) =
                    self.hovered_inspector_hitbox(inspector, &self.rendered_frame)
                {
                    inspector.select(inspector_id, self);
                }
            });
        } else if let Some(event) = event.downcast_ref::<crate::ScrollEvent>() {
            // This should be kept in sync with SCROLL_LINES in x11 platform.
            const SCROLL_LINES: f32 = 3.0;
            const SCROLL_PIXELS_PER_LAYER: f32 = 36.0;
            let delta_y = event
                .delta
                .pixel_delta(px(SCROLL_PIXELS_PER_LAYER / SCROLL_LINES))
                .y;
            inspector.update(cx, |inspector, _cx| {
                if let Some(depth) = inspector.pick_depth.as_mut() {
                    *depth += f32::from(delta_y) / SCROLL_PIXELS_PER_LAYER;
                    let max_depth = self.mouse_hit_test.ids.len() as f32 - 0.5;
                    if *depth < 0.0 {
                        *depth = 0.0;
                    } else if *depth > max_depth {
                        *depth = max_depth;
                    }
                    if let Some((_, inspector_id)) =
                        self.hovered_inspector_hitbox(inspector, &self.rendered_frame)
                    {
                        inspector.set_active_element_id(inspector_id, self);
                    }
                }
            });
        }
    }

    #[cfg(any(feature = "inspector", debug_assertions))]
    fn hovered_inspector_hitbox(
        &self,
        inspector: &Inspector,
        frame: &Frame,
    ) -> Option<(HitboxId, crate::InspectorElementId)> {
        if let Some(pick_depth) = inspector.pick_depth {
            let depth = (pick_depth as i64).try_into().unwrap_or(0);
            let max_skipped = self.mouse_hit_test.ids.len().saturating_sub(1);
            let skip_count = (depth as usize).min(max_skipped);
            for hitbox_id in self.mouse_hit_test.ids.iter().skip(skip_count) {
                if let Some(inspector_id) = frame.inspector_hitboxes.get(hitbox_id) {
                    return Some((*hitbox_id, inspector_id.clone()));
                }
            }
        }
        None
    }

    /// For testing: set the current modifier keys state.
    /// This does not generate any events.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_modifiers(&mut self, modifiers: Modifiers) {
        self.modifiers = modifiers;
    }

    /// For testing: simulate a mouse move event to the given position.
    /// This dispatches the event through the normal event handling path,
    /// which will trigger hover states and tooltips.
    #[cfg(any(test, feature = "test-support"))]
    pub fn simulate_mouse_move(&mut self, position: Point<Pixels>, cx: &mut App) {
        let event = PlatformInput::MouseMove(MouseMoveEvent {
            position,
            modifiers: self.modifiers,
            pressed_button: None,
        });
        let _ = self.dispatch_event(event, cx);
    }

    #[inline(never)]
    fn take_element_state(
        &mut self,
        global_id: &GlobalElementId,
        state_type: TypeId,
    ) -> ((GlobalElementId, TypeId), Option<ElementStateBox>) {
        let key = (global_id.clone(), state_type);
        self.next_frame.accessed_element_states.push(key.clone());
        let state = self
            .next_frame
            .element_states
            .remove(&key)
            .or_else(|| self.rendered_frame.element_states.remove(&key));
        (key, state)
    }

    #[inline(never)]
    fn insert_element_state(
        &mut self,
        key: (GlobalElementId, TypeId),
        state: ElementStateBox,
    ) -> Option<ElementStateBox> {
        self.next_frame.element_states.insert(key, state)
    }

    #[inline(never)]
    fn observe_keyed_state<S: 'static>(state: &Entity<S>, current_view: EntityId, cx: &mut App) {
        cx.observe(state, move |_, cx| {
            cx.notify(current_view);
        })
        .detach();
    }
}

// #[derive(Clone, Copy, Eq, PartialEq, Hash)]
slotmap::new_key_type! {
    /// A unique identifier for a window.
    pub struct WindowId;
}

impl WindowId {
    /// Converts this window ID to a `u64`.
    pub fn as_u64(&self) -> u64 {
        self.0.as_ffi()
    }
}

impl From<u64> for WindowId {
    fn from(value: u64) -> Self {
        WindowId(slotmap::KeyData::from_ffi(value))
    }
}

/// A handle to a window with a specific root view type.
/// Note that this does not keep the window alive on its own.
pub struct WindowHandle<V> {
    pub(crate) any_handle: AnyWindowHandle,
    state_type: PhantomData<fn(V) -> V>,
}

impl_deref!([V] WindowHandle<V> => mut any_handle: AnyWindowHandle);

impl<V> Debug for WindowHandle<V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowHandle")
            .field("any_handle", &self.any_handle.id.as_u64())
            .finish()
    }
}

impl<V: 'static + Render> WindowHandle<V> {
    /// Creates a new handle from a window ID.
    /// This does not check if the root type of the window is `V`.
    pub fn new(id: WindowId) -> Self {
        WindowHandle {
            any_handle: AnyWindowHandle {
                id,
                state_type: TypeId::of::<V>(),
                root_entity_type_name: std::any::type_name::<V>(),
            },
            state_type: PhantomData,
        }
    }

    /// Get the root view out of this window.
    ///
    /// This will fail if the window is closed or if the root view's type does not match `V`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn root<C>(&self, cx: &mut C) -> Result<Entity<V>>
    where
        C: AppContext,
    {
        cx.update_window(self.any_handle, |root_view, _, _| {
            root_view
                .downcast::<V>()
                .map_err(|_| anyhow!("the type of the window's root view has changed"))
        })?
    }

    /// Updates the root view of this window.
    ///
    /// This will fail if the window has been closed or if the root view's type does not match
    #[track_caller]
    pub fn update<C, R>(
        &self,
        cx: &mut C,
        update: impl FnOnce(&mut V, &mut Window, &mut Context<V>) -> R,
    ) -> Result<R>
    where
        C: AppContext,
    {
        cx.update_window(self.any_handle, |root_view, window, cx| {
            let view = root_view
                .downcast::<V>()
                .map_err(|_| anyhow!("the type of the window's root view has changed"))?;

            Ok(view.update(cx, |view, cx| update(view, window, cx)))
        })?
    }

    /// Read the root view out of this window.
    ///
    /// This will fail if the window is closed or if the root view's type does not match `V`.
    pub fn read<'a>(&self, cx: &'a App) -> Result<&'a V> {
        let x = cx
            .windows
            .get(self.id)
            .and_then(|window| {
                window
                    .as_deref()
                    .and_then(|window| window.root.clone())
                    .map(|root_view| root_view.downcast::<V>())
            })
            .context("window not found")?
            .map_err(|_| anyhow!("the type of the window's root view has changed"))?;

        Ok(x.read(cx))
    }

    /// Read the root view out of this window, with a callback
    ///
    /// This will fail if the window is closed or if the root view's type does not match `V`.
    pub fn read_with<C, R>(&self, cx: &C, read_with: impl FnOnce(&V, &App) -> R) -> Result<R>
    where
        C: AppContext,
    {
        cx.read_window(self, |root_view, cx| read_with(root_view.read(cx), cx))
    }

    /// Read the root view pointer off of this window.
    ///
    /// This will fail if the window is closed or if the root view's type does not match `V`.
    pub fn entity<C>(&self, cx: &C) -> Result<Entity<V>>
    where
        C: AppContext,
    {
        cx.read_window(self, |root_view, _cx| root_view)
    }

    /// Check if this window is 'active'.
    ///
    /// Will return `None` if the window is closed or currently
    /// borrowed.
    pub fn is_active(&self, cx: &mut App) -> Option<bool> {
        cx.update_window(self.any_handle, |_, window, _| window.is_window_active())
            .ok()
    }
}

impl<V> Copy for WindowHandle<V> {}

impl<V> Clone for WindowHandle<V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> PartialEq for WindowHandle<V> {
    fn eq(&self, other: &Self) -> bool {
        self.any_handle == other.any_handle
    }
}

impl<V> Eq for WindowHandle<V> {}

impl<V> Hash for WindowHandle<V> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.any_handle.hash(state);
    }
}

impl<V: 'static> From<WindowHandle<V>> for AnyWindowHandle {
    fn from(val: WindowHandle<V>) -> Self {
        val.any_handle
    }
}

/// A handle to a window with any root view type, which can be downcast to a window with a specific root view type.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct AnyWindowHandle {
    pub(crate) id: WindowId,
    state_type: TypeId,
    root_entity_type_name: &'static str,
}

impl AnyWindowHandle {
    /// Get the ID of this window.
    pub fn window_id(&self) -> WindowId {
        self.id
    }

    /// Returns the name of the window's declared root entity type.
    pub fn root_entity_type_name(&self) -> &'static str {
        self.root_entity_type_name
    }

    /// Attempt to convert this handle to a window handle with a specific root view type.
    /// If the types do not match, this will return `None`.
    pub fn downcast<T: 'static>(&self) -> Option<WindowHandle<T>> {
        if TypeId::of::<T>() == self.state_type {
            Some(WindowHandle {
                any_handle: *self,
                state_type: PhantomData,
            })
        } else {
            None
        }
    }

    /// Updates the state of the root view of this window.
    ///
    /// This will fail if the window has been closed.
    #[track_caller]
    pub fn update<C, R>(
        self,
        cx: &mut C,
        update: impl FnOnce(AnyView, &mut Window, &mut App) -> R,
    ) -> Result<R>
    where
        C: AppContext,
    {
        cx.update_window(self, update)
    }

    /// Read the state of the root view of this window.
    ///
    /// This will fail if the window has been closed.
    pub fn read<T, C, R>(self, cx: &C, read: impl FnOnce(Entity<T>, &App) -> R) -> Result<R>
    where
        C: AppContext,
        T: 'static,
    {
        let view = self
            .downcast::<T>()
            .context("the type of the window's root view has changed")?;

        cx.read_window(&view, read)
    }
}

impl HasWindowHandle for Window {
    fn window_handle(&self) -> Result<raw_window_handle::WindowHandle<'_>, HandleError> {
        self.platform_window.window_handle()
    }
}

impl HasDisplayHandle for Window {
    fn display_handle(
        &self,
    ) -> std::result::Result<raw_window_handle::DisplayHandle<'_>, HandleError> {
        self.platform_window.display_handle()
    }
}

/// An identifier for an [`Element`].
///
/// Can be constructed with a string, a number, or both, as well
/// as other internal representations.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum ElementId {
    /// The ID of a View element
    View(EntityId),
    /// An integer ID.
    Integer(u64),
    /// A string based ID.
    Name(SharedString),
    /// A UUID.
    Uuid(Uuid),
    /// An ID that's equated with a focus handle.
    FocusHandle(FocusId),
    /// A combination of a name and an integer.
    NamedInteger(SharedString, u64),
    /// A path.
    Path(Arc<std::path::Path>),
    /// A code location.
    CodeLocation(core::panic::Location<'static>),
    /// A labeled child of an element.
    NamedChild(Arc<ElementId>, SharedString),
    /// A byte array ID (used for text-anchors)
    OpaqueId([u8; 20]),
}

impl ElementId {
    /// Constructs an `ElementId::NamedInteger` from a name and `usize`.
    pub fn named_usize(name: impl Into<SharedString>, integer: usize) -> ElementId {
        Self::NamedInteger(name.into(), integer as u64)
    }
}

impl Display for ElementId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ElementId::View(entity_id) => write!(f, "view-{}", entity_id)?,
            ElementId::Integer(ix) => write!(f, "{}", ix)?,
            ElementId::Name(name) => write!(f, "{}", name)?,
            ElementId::FocusHandle(_) => write!(f, "FocusHandle")?,
            ElementId::NamedInteger(s, i) => write!(f, "{}-{}", s, i)?,
            ElementId::Uuid(uuid) => write!(f, "{}", uuid)?,
            ElementId::Path(path) => write!(f, "{}", path.display())?,
            ElementId::CodeLocation(location) => write!(f, "{}", location)?,
            ElementId::NamedChild(id, name) => write!(f, "{}-{}", id, name)?,
            ElementId::OpaqueId(opaque_id) => write!(f, "{:x?}", opaque_id)?,
        }

        Ok(())
    }
}

impl TryInto<SharedString> for ElementId {
    type Error = anyhow::Error;

    fn try_into(self) -> anyhow::Result<SharedString> {
        if let ElementId::Name(name) = self {
            Ok(name)
        } else {
            anyhow::bail!("element id is not string")
        }
    }
}

impl From<u64> for ElementId {
    fn from(id: u64) -> Self {
        ElementId::Integer(id)
    }
}

impl From<usize> for ElementId {
    fn from(id: usize) -> Self {
        ElementId::Integer(id as u64)
    }
}

impl From<i32> for ElementId {
    fn from(id: i32) -> Self {
        Self::Integer(id as u64)
    }
}

impl From<SharedString> for ElementId {
    fn from(name: SharedString) -> Self {
        ElementId::Name(name)
    }
}

impl From<String> for ElementId {
    fn from(name: String) -> Self {
        ElementId::Name(name.into())
    }
}

impl From<Arc<str>> for ElementId {
    fn from(name: Arc<str>) -> Self {
        ElementId::Name(name.into())
    }
}

impl From<Arc<std::path::Path>> for ElementId {
    fn from(path: Arc<std::path::Path>) -> Self {
        ElementId::Path(path)
    }
}

impl From<&'static str> for ElementId {
    fn from(name: &'static str) -> Self {
        ElementId::Name(SharedString::new_static(name))
    }
}

impl<'a> From<&'a FocusHandle> for ElementId {
    fn from(handle: &'a FocusHandle) -> Self {
        ElementId::FocusHandle(handle.id)
    }
}

impl From<(&'static str, EntityId)> for ElementId {
    fn from((name, id): (&'static str, EntityId)) -> Self {
        ElementId::NamedInteger(SharedString::new_static(name), id.as_u64())
    }
}

impl From<(&'static str, usize)> for ElementId {
    fn from((name, id): (&'static str, usize)) -> Self {
        ElementId::NamedInteger(SharedString::new_static(name), id as u64)
    }
}

impl From<(SharedString, usize)> for ElementId {
    fn from((name, id): (SharedString, usize)) -> Self {
        ElementId::NamedInteger(name, id as u64)
    }
}

impl From<(&'static str, u64)> for ElementId {
    fn from((name, id): (&'static str, u64)) -> Self {
        ElementId::NamedInteger(SharedString::new_static(name), id)
    }
}

impl From<Uuid> for ElementId {
    fn from(value: Uuid) -> Self {
        Self::Uuid(value)
    }
}

impl From<(&'static str, u32)> for ElementId {
    fn from((name, id): (&'static str, u32)) -> Self {
        ElementId::NamedInteger(SharedString::new_static(name), u64::from(id))
    }
}

impl<T: Into<SharedString>> From<(ElementId, T)> for ElementId {
    fn from((id, name): (ElementId, T)) -> Self {
        ElementId::NamedChild(Arc::new(id), name.into())
    }
}

impl From<&'static core::panic::Location<'static>> for ElementId {
    fn from(location: &'static core::panic::Location<'static>) -> Self {
        ElementId::CodeLocation(*location)
    }
}

impl From<[u8; 20]> for ElementId {
    fn from(opaque_id: [u8; 20]) -> Self {
        ElementId::OpaqueId(opaque_id)
    }
}

/// A rectangle to be rendered in the window at the given position and size.
/// Passed as an argument [`Window::paint_quad`].
#[derive(Clone)]
pub struct PaintQuad {
    /// The bounds of the quad within the window.
    pub bounds: Bounds<Pixels>,
    /// The radii of the quad's corners.
    pub corner_radii: Corners<Pixels>,
    /// The background color of the quad.
    pub background: Background,
    /// The widths of the quad's borders.
    pub border_widths: Edges<Pixels>,
    /// The color of the quad's borders.
    pub border_color: Hsla,
    /// The style of the quad's borders.
    pub border_style: BorderStyle,
    /// vue-native fork: CSS `corner-shape` of `corner_radii`.
    pub corner_shapes: Corners<CornerShape>,
}

/// Options for [`Window::paint_backdrop_blur_rect`].
#[derive(Clone, Copy, Debug)]
pub struct BackdropBlurEffect {
    /// Approximate uniform backdrop blur radius in logical pixels, matching the
    /// CSS `backdrop-filter: blur(<length>)` radius.
    ///
    /// Non-positive values are treated as zero. Renderers may clamp large radii
    /// to a fixed implementation limit.
    pub radius: Pixels,
    /// Tint color composited over the blurred backdrop.
    ///
    /// CSS models the element's own `background-color` as a separate paint over
    /// the filtered backdrop, so callers implementing `backdrop-filter` should
    /// leave this transparent and paint a normal quad instead.
    pub tint: Hsla,
}

impl BackdropBlurEffect {
    /// Create a backdrop blur effect with a uniform CSS-like radius.
    ///
    /// Non-positive values disable blur while still allowing a tint to be painted.
    pub fn new(radius: Pixels) -> Self {
        Self {
            radius,
            ..Self::default()
        }
    }

    /// Set a tint color composited over the blurred backdrop.
    pub fn tint(mut self, tint: impl Into<Hsla>) -> Self {
        self.tint = tint.into();
        self
    }
}

impl Default for BackdropBlurEffect {
    fn default() -> Self {
        Self {
            radius: px(20.),
            tint: transparent_black(),
        }
    }
}

impl PaintQuad {
    /// Sets the corner radii of the quad.
    pub fn corner_radii(self, corner_radii: impl Into<Corners<Pixels>>) -> Self {
        PaintQuad {
            corner_radii: corner_radii.into(),
            ..self
        }
    }

    /// Sets the border widths of the quad.
    pub fn border_widths(self, border_widths: impl Into<Edges<Pixels>>) -> Self {
        PaintQuad {
            border_widths: border_widths.into(),
            ..self
        }
    }

    /// Sets the border color of the quad.
    pub fn border_color(self, border_color: impl Into<Hsla>) -> Self {
        PaintQuad {
            border_color: border_color.into(),
            ..self
        }
    }

    /// Sets the background color of the quad.
    pub fn background(self, background: impl Into<Background>) -> Self {
        PaintQuad {
            background: background.into(),
            ..self
        }
    }

    /// vue-native fork: sets the CSS `corner-shape` of the quad's corners.
    pub fn corner_shapes(self, corner_shapes: Corners<CornerShape>) -> Self {
        PaintQuad {
            corner_shapes,
            ..self
        }
    }
}

/// vue-native: a host's smaller copy of an image that is about to be drawn
/// well below its own size.
///
/// The sprite atlas keeps one mip level and samples it LINEARLY, so a 1080 px
/// picture drawn at 40 px reads a 2×2 neighbourhood out of every 27×27 block
/// and aliases. [`Window::paint_image`] asks this function first, with the
/// image, the frame, and the size in device pixels the frame is about to be
/// drawn at; `Some` is drawn instead (its frame 0), from its own atlas tile.
/// `None` draws the image as it is. Called during paint, so it must be cheap
/// whenever it says `None`.
pub type ImageResampler =
    fn(&Arc<RenderImage>, usize, Size<DevicePixels>) -> Option<Arc<RenderImage>>;

static IMAGE_RESAMPLER: std::sync::OnceLock<ImageResampler> = std::sync::OnceLock::new();

/// vue-native: installs the process's [`ImageResampler`]. The first one
/// installed stays.
pub fn set_image_resampler(resampler: ImageResampler) {
    let _ = IMAGE_RESAMPLER.set(resampler);
}

/// Creates a quad with the given parameters.
pub fn quad(
    bounds: Bounds<Pixels>,
    corner_radii: impl Into<Corners<Pixels>>,
    background: impl Into<Background>,
    border_widths: impl Into<Edges<Pixels>>,
    border_color: impl Into<Hsla>,
    border_style: BorderStyle,
) -> PaintQuad {
    PaintQuad {
        bounds,
        corner_radii: corner_radii.into(),
        background: background.into(),
        border_widths: border_widths.into(),
        border_color: border_color.into(),
        border_style,
        corner_shapes: Corners::default(),
    }
}

/// Creates a filled quad with the given bounds and background color.
pub fn fill(bounds: impl Into<Bounds<Pixels>>, background: impl Into<Background>) -> PaintQuad {
    PaintQuad {
        bounds: bounds.into(),
        corner_radii: (0.).into(),
        background: background.into(),
        border_widths: (0.).into(),
        border_color: transparent_black(),
        border_style: BorderStyle::default(),
        corner_shapes: Corners::default(),
    }
}

/// Creates a rectangle outline with the given bounds, border color, and a 1px border width
pub fn outline(
    bounds: impl Into<Bounds<Pixels>>,
    border_color: impl Into<Hsla>,
    border_style: BorderStyle,
) -> PaintQuad {
    PaintQuad {
        bounds: bounds.into(),
        corner_radii: (0.).into(),
        background: transparent_black().into(),
        border_widths: (1.).into(),
        border_color: border_color.into(),
        border_style,
        corner_shapes: Corners::default(),
    }
}

/// vue-native fork: [`Shadow::inset`] for an outer shadow drawn outside the
/// element's border box only (CSS). The shaders cut the element out of it.
pub(crate) const SHADOW_OUTSIDE_BOX: u32 = 0;
/// vue-native fork: [`Shadow::inset`] for an inset shadow.
pub(crate) const SHADOW_INSET: u32 = 1;
/// vue-native fork: [`Shadow::inset`] for an outer shadow that also fills the
/// area under the border box ([`Window::paint_drop_shadows_under_box`]).
pub(crate) const SHADOW_UNDER_BOX: u32 = 2;

/// vue-native fork: an outer shadow's corner radius for a border-box corner of
/// radius `radius` and a spread of `spread` (CSS Backgrounds 3 §7.1.1). A
/// positive spread grows a rounded corner by the spread, and a corner rounded
/// by less than the spread by less, so a square corner stays square. A
/// negative spread shrinks it, down to 0.
fn spread_shadow_radius(radius: Pixels, spread: Pixels) -> Pixels {
    if spread <= Pixels::ZERO {
        return (radius + spread).max(Pixels::ZERO);
    }
    let ratio = radius / spread;
    if ratio >= 1.0 {
        radius + spread
    } else {
        radius + spread * (1.0 + (ratio - 1.0).powi(3))
    }
}

#[inline(never)]
fn with_element_arena_erased(callback: &mut dyn FnMut(&mut Arena)) -> Result<(), AccessError> {
    if let Some(arena_pointer) = CURRENT_ELEMENT_ARENA.try_with(Cell::get)? {
        // SAFETY: The pointer is valid for the duration of the draw operation
        // that set it, and we're being called during that same draw.
        let arena_cell = unsafe { &*arena_pointer };
        callback(&mut arena_cell.borrow_mut());
        Ok(())
    } else {
        ELEMENT_ARENA.try_with(|arena| callback(&mut arena.borrow_mut()))
    }
}

/// vue-native fork: snaps an element offset to device pixels. The offset is a sum (a cached
/// view's snapped origin plus a scroll offset, or the scroll offset alone, for the same content),
/// so it snaps the same way whatever whole pixels are in it: half up, after dropping float noise.
fn vn_snap_offset(value: Pixels, scale_factor: f32) -> Pixels {
    let device = (value.0 * scale_factor * 1024.0).round() / 1024.0;
    px((device + 0.5).floor() / scale_factor)
}

#[cfg(test)]
mod vn_snap_tests {
    use super::*;

    #[test]
    fn an_offset_snaps_the_same_with_or_without_whole_pixels_in_it() {
        for scale in [1.0_f32, 1.25, 1.5, 2.0] {
            for origin in [31_i32, 39, 104, 517] {
                for step in 0..40 {
                    let scroll = -10.0 - step as f32 * 0.125;
                    let whole = px(origin as f32 / scale);
                    let alone = vn_snap_offset(px(scroll), scale).0 * scale;
                    let summed = vn_snap_offset(whole + px(scroll), scale).0 * scale;
                    assert_eq!(
                        summed.round(),
                        origin as f32 + alone.round(),
                        "scroll {scroll} under origin {origin} at {scale}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_rounded_quad_splits_at_the_same_offsets_wherever_it_is() {
        let quad_at = |y: f32| Quad {
            bounds: Bounds::new(
                point(ScaledPixels(45.), ScaledPixels(y)),
                size(ScaledPixels(31.), ScaledPixels(31.)),
            ),
            corner_radii: Corners::all(ScaledPixels(15.5)),
            ..Default::default()
        };
        let inset = |y: f32| {
            let quad = quad_at(y);
            let inner = Window::largest_border_interior(&quad);
            (
                inner.origin.y.0 - quad.bounds.origin.y.0,
                quad.bounds.bottom().0 - inner.bottom().0,
            )
        };
        let first = inset(103.);
        assert_eq!(first.0.fract(), 0.0, "on a pixel edge");
        for y in [166., 229., 292., 355., 418., 481., 1003., 4099.] {
            assert_eq!(inset(y), first, "at {y}");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        cell::{Cell, RefCell},
        path::PathBuf,
        rc::Rc,
        time::Duration,
    };

    use crate::{
        AnyWindowHandle, AppContext as _, BackGestureEvent, BackGesturePhase, Bounds, ContentMask,
        Context, CursorStyle, DispatchPhase, DragMoveEvent, Empty, ExternalDragPayload,
        ExternalPaths, FileDragPaths, FileDropEvent, FocusHandle, InputEvent as _,
        InteractiveElement as _, IntoElement, KeyDownEvent, Keystroke, LongPressEvent, MouseButton,
        MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, Pixels, PlatformInput, Point,
        Render, RequestFrameOptions, ScaledPixels, StatefulInteractiveElement as _, Styled,
        TestAppContext, ThermalState, TouchDragEvent, TouchEvent, TouchId, TouchPhase, Underline,
        UnderlineStyle, Window, WindowAppearance, WindowOptions, canvas, div, hsla, point, px,
        size,
    };

    #[gpui::test]
    async fn test_focus_handle_release(cx: &mut TestAppContext) {
        let (handle, survivor) = cx.update(|cx| (cx.focus_handle(), cx.focus_handle()));
        let handle_id = handle.id;
        let weak_handle = handle.downgrade();
        let retained = handle.clone();
        drop(handle);

        cx.update(|_| {});
        cx.read(|cx| {
            let handles = cx.focus_handles.read();
            assert_eq!(handles.handles.len(), 2);
            assert!(handles.dropped_handles.is_empty());
        });
        assert_eq!(weak_handle.upgrade().as_ref(), Some(&retained));

        cx.background_spawn(async move { drop(retained) }).await;
        assert_eq!(weak_handle.upgrade(), None);
        cx.read(|cx| {
            assert_eq!(cx.focus_handles.read().dropped_handles, [handle_id]);
        });
        cx.update(|_| {});
        cx.read(|cx| {
            let handles = cx.focus_handles.read();
            assert_eq!(handles.handles.keys().collect::<Vec<_>>(), [survivor.id]);
            assert!(handles.dropped_handles.is_empty());
        });

        let replacements = cx.update(|cx| [cx.focus_handle(), cx.focus_handle()]);
        assert_eq!(weak_handle.upgrade(), None);
        cx.update(|cx| {
            drop(replacements);
            cx.defer(move |_| drop(survivor));
        });
        cx.read(|cx| {
            let handles = cx.focus_handles.read();
            assert_eq!(handles.handles.len(), 0);
            assert!(handles.dropped_handles.is_empty());
        });
    }

    #[gpui::test]
    fn test_dropped_focus_handle_blurs_only_its_windows(cx: &mut TestAppContext) {
        let windows = [
            cx.add_window(|_, _| EmptyView),
            cx.add_window(|_, _| EmptyView),
            cx.add_window(|_, _| EmptyView),
            cx.add_window(|_, _| EmptyView),
            cx.add_window(|_, _| EmptyView),
        ];
        let (handle, other_handle, survivor) =
            cx.update(|cx| (cx.focus_handle(), cx.focus_handle(), cx.focus_handle()));
        for window in &windows[..2] {
            window
                .update(cx, |_, window, cx| window.focus(&handle, cx))
                .expect("window exists");
        }
        windows[2]
            .update(cx, |_, window, cx| window.focus(&other_handle, cx))
            .expect("window exists");
        windows[3]
            .update(cx, |_, window, cx| window.focus(&survivor, cx))
            .expect("window exists");

        cx.update(|cx| {
            for _ in 0..1_000 {
                drop(cx.focus_handle());
            }
            drop((handle, other_handle));
        });
        for window in &windows[..3] {
            window
                .update(cx, |_, window, _| assert_eq!(window.focus, None))
                .expect("window exists");
        }
        windows[3]
            .update(cx, |_, window, cx| {
                assert_eq!(window.focused(cx).as_ref(), Some(&survivor));
                assert_eq!(window.focus_generation, 1);
            })
            .expect("window exists");
        windows[4]
            .update(cx, |_, window, _| {
                assert_eq!(window.focus, None);
                assert_eq!(window.focus_generation, 0);
            })
            .expect("window exists");
    }

    #[gpui::test]
    fn test_native_close_defers_app_access(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let platform_window = cx.test_window(window.into());
        {
            let app = cx.app.borrow_mut();
            platform_window.simulate_close();
            assert!(app.windows.contains_key(window.window_id()));
        }
        cx.run_until_parked();
        assert!(!cx.app.borrow().windows.contains_key(window.window_id()));
    }

    #[gpui::test]
    fn test_a_window_closed_by_its_own_frame_logs_no_error(cx: &mut TestAppContext) {
        struct Errors;
        thread_local!(static ERRORS: Cell<usize> = const { Cell::new(0) });
        impl log::Log for Errors {
            fn enabled(&self, metadata: &log::Metadata) -> bool {
                metadata.level() == log::Level::Error
            }
            fn log(&self, record: &log::Record) {
                if self.enabled(record.metadata()) {
                    ERRORS.with(|errors| errors.set(errors.get() + 1));
                }
            }
            fn flush(&self) {}
        }
        if log::set_logger(&Errors).is_ok() {
            log::set_max_level(log::LevelFilter::Error);
        }

        let window = cx.add_window(|_, _| EmptyView);
        let platform_window = cx.test_window(window.into());
        window
            .update(cx, |_, window, _| {
                window.refresh();
                window.on_next_frame(|window, _| window.remove_window());
            })
            .expect("window exists");
        let before = ERRORS.with(Cell::get);
        platform_window.simulate_frame_request(RequestFrameOptions {
            require_presentation: true,
            ..Default::default()
        });
        assert!(!cx.app.borrow().windows.contains_key(window.window_id()));
        assert_eq!(ERRORS.with(Cell::get), before);
    }

    #[cfg(feature = "profiler")]
    #[gpui::test]
    fn test_frame_requests_and_skips_are_journaled(cx: &mut TestAppContext) {
        use crate::FrameRequestSource;
        use crate::profiler::journal::{
            self, ForegroundJournalEntry, FrameSkipReason, IntervalBoundary,
        };
        use scheduler::Instant;

        cx.app.borrow_mut().mode = crate::app::GpuiMode::Production;
        let window = cx.add_window(|_, _| EmptyView);
        let platform_window = cx.test_window(window.into());
        platform_window.simulate_frame_request(RequestFrameOptions::default());
        let (journal, _guard) = journal::install_test_foreground_journal(64, 4);
        let mut collector = journal.collector();

        for (signal_at, source) in [
            (Some(Instant::now()), FrameRequestSource::NativeCallback),
            (Some(Instant::now()), FrameRequestSource::LocalSchedule),
            (None, FrameRequestSource::NativeCallback),
        ] {
            platform_window.simulate_frame_request(RequestFrameOptions {
                signal_at,
                signal_source: source,
                require_presentation: true,
                ..Default::default()
            });
            let entries = collector.collect_unseen().entries;
            let signal_index = entries
                .iter()
                .position(|entry| {
                    matches!(
                        entry,
                        ForegroundJournalEntry::PlatformSignal(signal)
                            if signal.window_id == window.window_id()
                                && signal.signal_at == signal_at
                                && signal.source == source
                                && signal_at.is_none_or(|at| signal.handled_at >= at)
                    )
                })
                .expect("frame request metadata");
            let skip_index = entries
                .iter()
                .position(|entry| {
                    matches!(
                        entry,
                        ForegroundJournalEntry::Boundary(IntervalBoundary::FrameSkipped(skipped))
                            if skipped.window_id == window.window_id()
                                && skipped.reason == FrameSkipReason::NoRenderNeeded
                    )
                })
                .expect("completed no-render boundary");
            assert!(signal_index < skip_index);
        }
    }

    #[cfg(feature = "profiler")]
    #[gpui::test]
    fn test_frame_demand_survives_throttling(cx: &mut TestAppContext) {
        use crate::profiler::journal::{
            self, ForegroundJournalEntry, FrameSkipReason, IntervalBoundary,
        };
        use scheduler::Instant;

        // Test mode draws during effect flushing, bypassing platform frame throttling.
        cx.app.borrow_mut().mode = crate::app::GpuiMode::Production;
        let (journal, _guard) = journal::install_test_foreground_journal(256, 4);
        let mut collector = journal.collector();
        for (initially_dirty, schedule_callback) in [(true, false), (false, true)] {
            // Keep the throttle closed without depending on short wall-clock deadlines.
            let window = cx
                .app
                .borrow_mut()
                .open_window(
                    WindowOptions {
                        inactive_frame_interval: Some(Duration::from_secs(3600)),
                        ..Default::default()
                    },
                    |_, cx| cx.new(|_| EmptyView),
                )
                .expect("open inactive test window");
            let platform_window = cx.test_window(window.into());
            platform_window.simulate_active_status_change(false);
            platform_window.simulate_frame_request(RequestFrameOptions::default());
            let callback_ran = Rc::new(Cell::new(false));
            let draws_before = window
                .update(cx, |_, window, _| {
                    let draws_before = window
                        .frame_duration_snapshot()
                        .draw_duration_histogram
                        .len();
                    if initially_dirty {
                        window.refresh();
                    }
                    if schedule_callback {
                        window.on_next_frame({
                            let callback_ran = callback_ran.clone();
                            move |window, _| {
                                callback_ran.set(true);
                                window.refresh();
                            }
                        });
                    }
                    draws_before
                })
                .expect("schedule throttled frame");
            // Skips only seal retained work, so give the throttled skip some.
            let input_at = Instant::now();
            journal::record_input(journal::InputTiming {
                kind: "test",
                start: input_at,
                end: input_at,
                caused_invalidation: false,
            });
            collector.collect_unseen();
            let wakes_before = platform_window.frame_wake_count();
            platform_window.simulate_frame_request(RequestFrameOptions {
                signal_at: Some(Instant::now()),
                ..Default::default()
            });
            window
                .update(cx, |_, window, _| {
                    assert_eq!(
                        window
                            .frame_duration_snapshot()
                            .draw_duration_histogram
                            .len(),
                        draws_before,
                    );
                })
                .expect("inspect deferred frame");
            assert!(!callback_ran.get());
            assert!(platform_window.frame_scheduled());
            assert!(platform_window.frame_wake_count() > wakes_before);
            assert!(collector.collect_unseen().entries.iter().any(|entry| {
                matches!(
                    entry,
                    ForegroundJournalEntry::Boundary(IntervalBoundary::FrameSkipped(skipped))
                        if skipped.window_id == window.window_id()
                            && skipped.reason == FrameSkipReason::InactiveFrameRateLimit
                )
            }));
            platform_window.simulate_frame_request(RequestFrameOptions {
                signal_at: Some(Instant::now()),
                require_presentation: true,
                ..Default::default()
            });
            window
                .update(cx, |_, window, _| {
                    assert_eq!(
                        window
                            .frame_duration_snapshot()
                            .draw_duration_histogram
                            .len(),
                        draws_before + 1,
                    );
                })
                .expect("inspect presented frame");
            assert_eq!(callback_ran.get(), schedule_callback);
        }
    }

    #[cfg(feature = "profiler")]
    #[gpui::test]
    fn test_throttled_input_records_no_input_latency(cx: &mut TestAppContext) {
        struct NotifiesOnMouseMove;

        impl Render for NotifiesOnMouseMove {
            fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
                div()
                    .size_full()
                    .on_mouse_move(cx.listener(|_, _, _, cx| cx.notify()))
            }
        }

        // Test mode draws during effect flushing, bypassing platform frame throttling.
        cx.app.borrow_mut().mode = crate::app::GpuiMode::Production;
        let window = cx
            .app
            .borrow_mut()
            .open_window(
                WindowOptions {
                    // Keep the throttle closed without depending on short
                    // wall-clock deadlines.
                    inactive_frame_interval: Some(Duration::from_secs(3600)),
                    ..Default::default()
                },
                |_, cx| cx.new(|_| NotifiesOnMouseMove),
            )
            .expect("open test window");
        let mut platform_window = cx.test_window(window.into());
        let unthrottled_frame = RequestFrameOptions {
            require_presentation: true,
            ..Default::default()
        };
        let move_mouse = |platform_window: &mut crate::TestWindow, x| {
            platform_window.simulate_input(PlatformInput::MouseMove(MouseMoveEvent {
                position: point(px(x), px(10.)),
                pressed_button: None,
                modifiers: Default::default(),
            }));
        };
        // Input latency, dirty-to-present and draw sample counts.
        let samples = |cx: &mut TestAppContext| {
            window
                .update(cx, |_, window, _| {
                    let frames = window.frame_duration_snapshot();
                    (
                        window.input_latency_snapshot().latency_histogram.len(),
                        frames.dirty_to_present_histogram.len(),
                        frames.draw_duration_histogram.len(),
                    )
                })
                .expect("read window profiler")
        };

        platform_window.simulate_active_status_change(false);
        platform_window.simulate_frame_request(unthrottled_frame);
        let (_, dirty_before, draws_before) = samples(cx);

        move_mouse(&mut platform_window, 10.);
        platform_window.simulate_frame_request(RequestFrameOptions::default());
        assert_eq!(
            samples(cx),
            (0, dirty_before, draws_before),
            "the inactive window's frame should be throttled"
        );
        move_mouse(&mut platform_window, 20.);
        platform_window.simulate_frame_request(unthrottled_frame);
        assert_eq!(samples(cx), (0, dirty_before, draws_before + 1));

        platform_window.simulate_active_status_change(true);
        platform_window.simulate_frame_request(unthrottled_frame);
        move_mouse(&mut platform_window, 30.);
        platform_window.simulate_frame_request(RequestFrameOptions::default());
        let (input_samples, dirty_samples, _) = samples(cx);
        assert_eq!(input_samples, 1);
        assert!(dirty_samples > dirty_before);
    }

    /// A stale cache is only visible if the snapshot reports GPUI's cached
    /// value separately from what the platform reports now.
    #[gpui::test]
    fn test_debug_state_reports_cached_and_platform_values(cx: &mut TestAppContext) {
        use crate::WindowVisibility;

        let window = cx.add_window(|_, _| EmptyView);
        let window_id = window.window_id().as_u64();
        let window_state = |cx: &mut TestAppContext| {
            let state = cx.update(|cx| cx.debug_state());
            state["windows"]
                .as_array()
                .and_then(|windows| windows.iter().find(|window| window["id"] == window_id))
                .cloned()
                .expect("the open window is listed")
        };

        let state = window_state(cx);
        assert_eq!(state["visibility"]["cached"], "Visible");
        assert_eq!(state["visibility"]["platform"], "Visible");

        cx.test_window(window.into())
            .simulate_visibility_change(WindowVisibility::Hidden);
        let state = window_state(cx);
        assert_eq!(state["visibility"]["cached"], "Hidden");
        assert_eq!(state["visibility"]["platform"], "Hidden");
    }

    /// Visibility transitions reach observers exactly once each, with the new
    /// state already stored on the window, and never wake the platform for a
    /// frame: the platform requests one itself when it resumes presenting.
    #[gpui::test]
    fn test_window_visibility(cx: &mut TestAppContext) {
        use crate::WindowVisibility;

        let window = cx.add_window(|_, _| EmptyView);
        let observed = Rc::new(RefCell::new(Vec::new()));
        let _subscription = window
            .update(cx, {
                let observed = observed.clone();
                move |_, window, _| {
                    assert_eq!(window.visibility(), WindowVisibility::Visible);
                    assert!(window.is_visible());
                    window.observe_window_visibility(move |visibility, window, _| {
                        assert_eq!(window.visibility(), visibility);
                        observed.borrow_mut().push(visibility);
                    })
                }
            })
            .unwrap();
        let test_window = cx.test_window(window.into());
        let frame_wake_count = test_window.frame_wake_count();

        test_window.simulate_visibility_change(WindowVisibility::Hidden);
        assert_eq!(*observed.borrow(), [WindowVisibility::Hidden]);
        window
            .update(cx, |_, window, _| assert!(!window.is_visible()))
            .unwrap();

        // Platforms may report the same state again; observers only see changes.
        test_window.simulate_visibility_change(WindowVisibility::Hidden);
        assert_eq!(observed.borrow().len(), 1);

        test_window.simulate_visibility_change(WindowVisibility::Visible);
        assert_eq!(
            *observed.borrow(),
            [WindowVisibility::Hidden, WindowVisibility::Visible]
        );
        window
            .update(cx, |_, window, _| assert!(window.is_visible()))
            .unwrap();
        assert_eq!(test_window.frame_wake_count(), frame_wake_count);
    }

    /// App learns display state from the platform's display notifications,
    /// and a window from the platform's report of which display it is on.
    #[gpui::test]
    fn test_display_tracking(cx: &mut TestAppContext) {
        use crate::{DisplayChanges, DisplayEvent, DisplayId, Subscription};

        let sixty_hertz = Duration::from_secs(1) / 60;
        let one_hundred_twenty_hertz = Duration::from_secs(1) / 120;
        let one_hundred_forty_four_hertz = Duration::from_secs(1) / 144;

        let display_events = Rc::new(RefCell::new(Vec::new()));
        let _display_subscription = cx.update({
            let display_events = display_events.clone();
            move |cx| cx.observe_displays(move |event, _| display_events.borrow_mut().push(event))
        });

        let window = cx.add_window(|window, cx| DisplayTracker {
            refresh_intervals: Vec::new(),
            _subscription: cx.observe_window_display(
                window,
                |tracker: &mut DisplayTracker, window, cx| {
                    tracker.refresh_intervals.push(window.refresh_interval(cx));
                },
            ),
        });
        let window_notifications = Rc::new(RefCell::new(Vec::new()));
        let _window_subscription = window
            .update(cx, {
                let window_notifications = window_notifications.clone();
                move |_, window, cx| {
                    assert_eq!(window.refresh_interval(cx), Some(sixty_hertz));
                    window.observe_window_display(move |window, cx| {
                        window_notifications
                            .borrow_mut()
                            .push((window.display_id, window.refresh_interval(cx)));
                    })
                }
            })
            .unwrap();
        let test_window = cx.test_window(window.into());

        // The window may hear that it moved before App hears the display was
        // connected. App learns about the display before the window's
        // observers run, and the platform's later notification changes
        // nothing.
        cx.test_platform()
            .connect_display(DisplayId(2), Some(one_hundred_twenty_hertz));
        test_window.simulate_move_to_display(DisplayId(2));
        assert_eq!(
            window_notifications.take(),
            [(Some(DisplayId(2)), Some(one_hundred_twenty_hertz))]
        );
        assert_eq!(display_events.take(), [DisplayEvent::Added(DisplayId(2))]);
        cx.simulate_display_refresh_interval_change(DisplayId(2), Some(one_hundred_twenty_hertz));
        assert!(window_notifications.borrow().is_empty());

        // Platforms may report a move that isn't one.
        test_window.simulate_move_to_display(DisplayId(2));
        assert!(window_notifications.borrow().is_empty());

        cx.simulate_display_refresh_interval_change(
            DisplayId(2),
            Some(one_hundred_forty_four_hertz),
        );
        assert_eq!(
            window_notifications.take(),
            [(Some(DisplayId(2)), Some(one_hundred_forty_four_hertz))]
        );

        // Changes to a display the window isn't on don't notify it.
        cx.simulate_display_refresh_interval_change(DisplayId(1), Some(one_hundred_twenty_hertz));
        cx.simulate_display_removed(DisplayId(1));
        assert!(window_notifications.borrow().is_empty());

        assert_eq!(
            display_events.take(),
            [
                DisplayEvent::Changed {
                    id: DisplayId(2),
                    changes: DisplayChanges::REFRESH_INTERVAL,
                },
                DisplayEvent::Changed {
                    id: DisplayId(1),
                    changes: DisplayChanges::REFRESH_INTERVAL,
                },
                DisplayEvent::Removed(DisplayId(1)),
            ]
        );
        window
            .update(cx, |tracker, _, _| {
                assert_eq!(
                    tracker.refresh_intervals,
                    [
                        Some(one_hundred_twenty_hertz),
                        Some(one_hundred_forty_four_hertz)
                    ]
                );
            })
            .unwrap();

        struct DisplayTracker {
            refresh_intervals: Vec<Option<Duration>>,
            _subscription: Subscription,
        }

        impl Render for DisplayTracker {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                Empty
            }
        }
    }

    #[gpui::test]
    fn test_window_opened_from_bounds_observer_uses_new_bounds(cx: &mut TestAppContext) {
        use crate::Subscription;

        struct BoundsObserver {
            _subscription: Subscription,
        }

        impl Render for BoundsObserver {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                Empty
            }
        }

        let opened_window = Rc::new(Cell::new(None));
        let window = cx.add_window({
            let opened_window = opened_window.clone();
            move |window, cx| BoundsObserver {
                _subscription: cx.observe_window_bounds(window, move |_, _, cx| {
                    let handle = cx
                        .open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView))
                        .unwrap();
                    opened_window.set(Some(AnyWindowHandle::from(handle)));
                }),
            }
        });
        window
            .update(cx, |_, window, _| window.activate_window())
            .unwrap();

        let new_size = size(px(400.), px(300.));
        cx.simulate_window_resize(window.into(), new_size);

        let opened_window = opened_window
            .take()
            .expect("bounds observer should have opened a window");
        let opened_size = opened_window
            .update(cx, |_, window, _| window.bounds().size)
            .unwrap();
        assert_eq!(opened_size, new_size);
    }

    #[gpui::test]
    fn test_resize_reported_while_app_is_borrowed_runs_later(cx: &mut TestAppContext) {
        use crate::Subscription;

        struct BoundsObserver {
            _subscription: Subscription,
        }

        impl Render for BoundsObserver {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                Empty
            }
        }

        let observed = Rc::new(Cell::new(None));
        let window = cx.add_window({
            let observed = observed.clone();
            move |window, cx| BoundsObserver {
                _subscription: cx.observe_window_bounds(window, move |_, window, _| {
                    observed.set(Some(window.bounds().size));
                }),
            }
        });
        let mut platform_window = cx.test_window(window.into());

        let new_size = size(px(420.), px(310.));
        cx.update(|_| platform_window.simulate_resize(new_size));
        cx.run_until_parked();

        assert_eq!(observed.get(), Some(new_size));
    }

    #[gpui::test]
    fn test_fully_visible_bounds_preserve_layout_viewport(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let mut platform_window = cx.test_window(window.into());
        platform_window.simulate_resize(size(px(400.), px(800.)));
        window
            .update(cx, |_, window, _| {
                assert_eq!(
                    window.visual_viewport_bounds(),
                    Bounds::new(Point::default(), size(px(400.), px(800.)))
                );
                assert_eq!(
                    window.fully_visible_bounds(),
                    window.visual_viewport_bounds()
                );
            })
            .unwrap();

        platform_window.simulate_frame_request(RequestFrameOptions::default());
        let wakes = platform_window.frame_wake_count();
        let visual_bounds = Bounds::new(point(px(10.), px(40.)), size(px(380.), px(460.)));
        platform_window.simulate_visual_viewport_change(visual_bounds);
        assert!(platform_window.frame_wake_count() > wakes);
        platform_window.simulate_frame_request(RequestFrameOptions::default());
        let wakes = platform_window.frame_wake_count();
        let insets = crate::WindowInsets {
            safe_area: crate::Edges {
                top: px(60.),
                right: px(20.),
                bottom: px(30.),
                left: px(-10.),
            },
            ime: crate::Edges {
                bottom: px(350.),
                ..Default::default()
            },
            ..Default::default()
        };
        platform_window.simulate_insets_change(insets.clone());
        assert!(platform_window.frame_wake_count() > wakes);
        window
            .update(cx, |_, window, cx| {
                let focus = cx.focus_handle();
                window.focus(&focus, cx);
                assert_eq!(window.insets(), insets);
                assert_eq!(window.viewport_size(), size(px(400.), px(800.)));
                assert_eq!(window.visual_viewport_bounds(), visual_bounds);
                assert_eq!(
                    window.fully_visible_bounds(),
                    Bounds::new(point(px(10.), px(60.)), size(px(370.), px(390.)))
                );
                window.request_virtual_keyboard();
                window.dismiss_virtual_keyboard();
                assert!(focus.is_focused(window));
                assert_eq!(window.viewport_size(), size(px(400.), px(800.)));
            })
            .unwrap();
        assert_eq!(platform_window.virtual_keyboard_requests(), 1);
        assert_eq!(platform_window.virtual_keyboard_dismissals(), 1);

        platform_window.simulate_insets_change(crate::WindowInsets {
            safe_area: crate::Edges {
                top: px(900.),
                left: px(500.),
                ..Default::default()
            },
            ..Default::default()
        });
        window
            .update(cx, |_, window, _| {
                assert_eq!(
                    window.fully_visible_bounds().size,
                    size(Pixels::ZERO, Pixels::ZERO)
                );
            })
            .unwrap();

        // Some backends update geometry snapshots without delivering inset callbacks.
        use crate::PlatformWindow as _;
        platform_window.on_insets_changed(Box::new(|_| {}));
        platform_window.simulate_insets_change(crate::WindowInsets::default());
        window
            .update(cx, |_, window, _| {
                assert_eq!(window.insets(), crate::WindowInsets::default());
            })
            .unwrap();
    }

    #[test]
    fn frame_throttle_tracks_display_refreshes() {
        let start = super::Instant::now();
        for (elapsed, interval) in [
            (Duration::from_micros(16_666), Duration::from_micros(16_667)),
            (Duration::from_micros(33_332), Duration::from_micros(33_333)),
        ] {
            let mut pacer = super::FramePacer::default();
            assert!(!pacer.should_defer(start, Some(interval)));
            assert!(pacer.should_defer(start + elapsed / 2, Some(interval)));
            assert!(!pacer.should_defer(start + elapsed, Some(interval)));
        }
    }

    #[test]
    fn frame_throttle_preserves_cadence_without_catching_up_after_stalls() {
        let start = super::Instant::now();
        let interval = Duration::from_micros(33_333);
        let mut pacer = super::FramePacer::default();
        assert!(!pacer.should_defer(start, Some(interval)));
        let delayed_frame = start + interval + Duration::from_millis(5);
        assert!(!pacer.should_defer(delayed_frame, Some(interval)));
        assert!(pacer.should_defer(start + interval + interval / 2, Some(interval)));
        assert!(!pacer.should_defer(start + interval * 2, Some(interval)));

        // Even a stall just short of another full interval must not cause a burst.
        let after_stall = start + interval * 4 - Duration::from_millis(1);
        assert!(!pacer.should_defer(after_stall, Some(interval)));
        assert!(pacer.should_defer(after_stall + interval / 2, Some(interval)));
        assert!(!pacer.should_defer(after_stall + interval, Some(interval)));
        // Mandatory presentation bypasses the limit and establishes a fresh cadence.
        let mandatory_frame = after_stall + interval + Duration::from_millis(2);
        assert!(!pacer.should_defer(mandatory_frame, None));
        assert!(pacer.should_defer(mandatory_frame + interval / 2, Some(interval)));
    }

    #[test]
    fn power_modes_preserve_frame_limits() {
        let options = WindowOptions::default();
        for (power_mode, active_interval, thermal_interval) in [
            (
                crate::PowerMode::LowPower,
                Some(Duration::from_micros(33_333)),
                Duration::from_micros(33_333),
            ),
            (
                crate::PowerMode::Unknown,
                None,
                Duration::from_micros(16_667),
            ),
            (
                crate::PowerMode::Balanced,
                None,
                Duration::from_micros(16_667),
            ),
            (
                crate::PowerMode::HighPower,
                None,
                Duration::from_micros(16_667),
            ),
        ] {
            assert_eq!(
                super::minimum_frame_interval(
                    true,
                    false,
                    options.inactive_frame_interval,
                    options.low_power_frame_interval,
                    options.thermal_frame_interval,
                    ThermalState::Nominal,
                    power_mode,
                ),
                active_interval,
            );
            assert_eq!(
                super::minimum_frame_interval(
                    true,
                    false,
                    options.inactive_frame_interval,
                    options.low_power_frame_interval,
                    options.thermal_frame_interval,
                    ThermalState::Serious,
                    power_mode,
                ),
                Some(thermal_interval),
            );
        }
    }

    #[test]
    fn frame_limits_combine_enabled_intervals() {
        let short = Some(Duration::from_millis(10));
        let long = Some(Duration::from_millis(100));
        for (inactive, low_power, thermal, expected) in [
            (long, short, short, long),
            (short, long, short, long),
            (short, short, long, long),
            (long, None, None, long),
            (None, long, None, long),
            (None, None, long, long),
            (None, None, None, None),
        ] {
            assert_eq!(
                super::minimum_frame_interval(
                    true,
                    true,
                    inactive,
                    low_power,
                    thermal,
                    ThermalState::Critical,
                    crate::PowerMode::LowPower,
                ),
                expected,
            );
        }
        assert_eq!(
            super::minimum_frame_interval(
                false,
                true,
                long,
                long,
                long,
                ThermalState::Critical,
                crate::PowerMode::LowPower,
            ),
            None,
        );
    }

    struct EmptyView;

    impl Render for EmptyView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            div()
        }
    }

    struct OpensWindowOnPaint {
        opened: Rc<Cell<bool>>,
    }

    impl Render for OpensWindowOnPaint {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let opened = self.opened.clone();
            div()
                .size_full()
                .child(canvas(
                    |_, _, _| {},
                    move |_, _, _window, cx| {
                        if !opened.replace(true) {
                            cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| EmptyView))
                                .unwrap();
                        }
                    },
                ))
                // Siblings painted after the canvas: their elements were
                // allocated in the arena before the nested draw, so they detect
                // a mid-draw arena clear when painted afterwards.
                .child(div().child("after"))
        }
    }

    /// Opening a window synchronously draws it and requests an element arena
    /// clear. When that happens from within another window's draw (here: from
    /// an element's paint), the clear must be deferred until the outer draw
    /// finishes, or the outer draw's arena-allocated elements would be freed
    /// out from under it.
    #[test]
    fn test_window_opened_during_draw_defers_arena_clear() {
        let mut cx = TestAppContext::single();

        let opened = Rc::new(Cell::new(false));
        // add_window draws once, which runs the nested open_window mid-draw.
        let window = cx.add_window({
            let opened = opened.clone();
            move |_, _| OpensWindowOnPaint { opened }
        });

        assert!(opened.get());
        assert_eq!(cx.windows().len(), 2);

        // The deferred clear must actually run once the outer draw unwinds:
        // subsequent draws of both windows work against a fresh arena.
        cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();
    }

    #[test]
    fn test_scale_factor_change_preserves_bounds_and_survives_resize() {
        let mut cx = TestAppContext::single();
        let window = cx.add_window(|_, _| EmptyView);
        let handle: AnyWindowHandle = window.into();
        let window_state = |cx: &mut TestAppContext| {
            cx.update_window(handle, |_, window, _| {
                (
                    window.scale_factor(),
                    window.bounds(),
                    window.viewport_size(),
                )
            })
            .unwrap()
        };

        let (scale_factor, mut expected_bounds, _) = window_state(&mut cx);
        assert_eq!(scale_factor, 2.0);

        for (scale_factor, resized_size) in [
            (1.0, size(px(800.), px(600.))),
            (1.25, size(px(640.), px(480.))),
            (2.0, size(px(1024.), px(768.))),
        ] {
            cx.simulate_window_scale_factor_change(handle, scale_factor);
            assert_eq!(
                window_state(&mut cx),
                (scale_factor, expected_bounds, expected_bounds.size)
            );

            cx.simulate_window_resize(handle, resized_size);
            expected_bounds.size = resized_size;
            assert_eq!(
                window_state(&mut cx),
                (scale_factor, expected_bounds, resized_size)
            );
        }
    }

    #[gpui::test]
    fn test_fullscreen_toggle_reports_current_bounds(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let handle = AnyWindowHandle::from(window);
        let notifications = Rc::new(Cell::new(0));
        window
            .update(cx, {
                let notifications = notifications.clone();
                |_, window, cx| {
                    cx.observe_window_bounds(window, move |_, _, _| {
                        notifications.set(notifications.get() + 1)
                    })
                    .detach();
                }
            })
            .unwrap();
        let window_state = |cx: &mut TestAppContext| {
            cx.update_window(handle, |_, window, _| {
                (
                    window.is_fullscreen(),
                    window.bounds().size,
                    window.viewport_size(),
                )
            })
            .unwrap()
        };
        let initial_size = window_state(cx).1;

        window
            .update(cx, |_, window, _| window.toggle_fullscreen())
            .unwrap();
        cx.run_until_parked();
        assert_eq!(window_state(cx), (true, initial_size, initial_size));
        assert_eq!(notifications.get(), 1);

        let resized_size = size(px(800.), px(600.));
        window
            .update(cx, |_, window, _| window.toggle_fullscreen())
            .unwrap();
        cx.simulate_window_resize(handle, resized_size);
        cx.run_until_parked();
        assert_eq!(window_state(cx), (false, resized_size, resized_size));
    }

    /// Platforms that stop requesting frames for idle windows (currently web)
    /// rely on the frame waker firing whenever frame demand arises; a demand
    /// source that skips the waker shows up there as a window that silently
    /// stops repainting until unrelated activity wakes it.
    #[gpui::test]
    fn test_frame_waker_fires_on_frame_demand(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let test_window = cx.test_window(window.into());
        // This test exercises idle wakeups, not the inactive-window frame limit.
        test_window.simulate_active_status_change(true);

        // Windows start dirty, and that can predate waker installation;
        // installing the waker must deliver the pending wake or the first
        // frame would never be requested.
        assert!(
            test_window.frame_wake_count() >= 1,
            "opening a window must wake the frame source for the initial frame"
        );

        // Serve outstanding demand (present the frame drawn by `add_window`).
        test_window.simulate_frame_request(RequestFrameOptions::default());

        // An idle window must not wake on clean frames or plain updates, or
        // the frame source could never stop.
        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(RequestFrameOptions::default());
        window.update(cx, |_, _, _| {}).unwrap();
        assert_eq!(
            test_window.frame_wake_count(),
            baseline,
            "clean frames and non-notifying updates must not wake the frame source"
        );

        // Notifying a view in an idle window is the core demand signal.
        window.update(cx, |_, _, cx| cx.notify()).unwrap();
        assert!(
            test_window.frame_wake_count() > baseline,
            "notifying a view in an idle window must wake the frame source"
        );

        // Serving that demand returns to idle without further wakes.
        test_window.simulate_frame_request(RequestFrameOptions::default());
        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(RequestFrameOptions::default());
        assert_eq!(
            test_window.frame_wake_count(),
            baseline,
            "serving demand must return the window to idle"
        );

        // Next-frame callbacks create demand without dirtying the window.
        window
            .update(cx, |_, window, _| window.on_next_frame(|_, _| {}))
            .unwrap();
        assert!(
            test_window.frame_wake_count() > baseline,
            "scheduling a next-frame callback in an idle window must wake the frame source"
        );
    }

    /// A passive next-frame callback rides along with the next delivered frame
    /// but never wakes the frame source, even when it re-arms itself.
    #[gpui::test]
    fn test_passive_next_frame_callbacks_are_not_demand(cx: &mut TestAppContext) {
        fn rearm(window: &mut Window, runs: Rc<Cell<usize>>) {
            runs.set(runs.get() + 1);
            window.on_next_frame_passive(move |window, _| rearm(window, runs));
        }
        let window = cx.add_window(|_, _| EmptyView);
        let test_window = cx.test_window(window.into());
        test_window.simulate_frame_request(RequestFrameOptions::default());

        let runs = Rc::new(Cell::new(0));
        let baseline = test_window.frame_wake_count();
        window
            .update(cx, {
                let runs = runs.clone();
                move |_, window, _| {
                    window.on_next_frame_passive(move |window, _| rearm(window, runs))
                }
            })
            .unwrap();
        assert_eq!(
            test_window.frame_wake_count(),
            baseline,
            "queueing a passive callback is not demand"
        );

        test_window.simulate_frame_request(RequestFrameOptions {
            require_presentation: true,
            ..Default::default()
        });
        test_window.simulate_frame_request(RequestFrameOptions {
            require_presentation: true,
            ..Default::default()
        });
        assert_eq!(
            runs.get(),
            2,
            "a passive callback runs with every delivered frame"
        );
        assert_eq!(
            test_window.frame_wake_count(),
            baseline,
            "a re-arming passive pump never wakes the frame source"
        );

        // Real demand next to the passive pump still wakes it.
        window
            .update(cx, |_, window, _| window.on_next_frame(|_, _| {}))
            .unwrap();
        assert!(test_window.frame_wake_count() > baseline);
    }

    /// A frame request that arrives while next-frame callbacks are pending
    /// must never strand them: either the frame runs them, or (when the
    /// inactive-window frame-rate throttle defers the frame) the waker fires
    /// so another request is delivered.
    #[gpui::test]
    fn test_pending_next_frame_callbacks_are_not_stranded(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let test_window = cx.test_window(window.into());
        // Establish a recent last-frame time so the inactive-window throttle
        // can engage on the next request.
        test_window.simulate_frame_request(RequestFrameOptions::default());

        let callback_ran = Rc::new(Cell::new(false));
        window
            .update(cx, {
                let callback_ran = callback_ran.clone();
                move |_, window, _| {
                    window.on_next_frame(move |_, _| callback_ran.set(true));
                }
            })
            .unwrap();

        let baseline = test_window.frame_wake_count();
        test_window.simulate_frame_request(RequestFrameOptions::default());
        // The test window is inactive, so this request throttles to ~30fps
        // when it lands within the throttle interval of the previous frame
        // (the common case here, but timing-dependent): the callback is
        // deferred and the waker must re-arm the frame source. On a slow run
        // the request instead lands outside the interval and runs the
        // callback directly.
        assert!(
            test_window.frame_wake_count() > baseline || callback_ran.get(),
            "a frame request with pending next-frame callbacks must either run them or re-arm the frame source"
        );
    }

    #[gpui::test]
    fn test_window_reports_no_raw_handle_instead_of_panicking(cx: &mut TestAppContext) {
        use raw_window_handle::{HandleError, HasDisplayHandle as _, HasWindowHandle as _};

        let window = cx.add_window(|_, _| EmptyView);
        window
            .update(cx, |_, window, _| {
                assert!(matches!(
                    window.window_handle(),
                    Err(HandleError::NotSupported)
                ));
                assert!(matches!(
                    window.display_handle(),
                    Err(HandleError::NotSupported)
                ));
            })
            .unwrap();
    }

    #[gpui::test]
    fn test_appearance_change_runs_after_app_update(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| EmptyView);
        let observed_appearance = Rc::new(Cell::new(None));
        let _subscription = window
            .update(cx, {
                let observed_appearance = observed_appearance.clone();
                move |_, window, _| {
                    window.observe_window_appearance(move |window, _| {
                        observed_appearance.set(Some(window.appearance()));
                    })
                }
            })
            .unwrap();
        let test_window = cx.test_window(window.into());

        cx.update(|_| {
            test_window.simulate_appearance_change(WindowAppearance::Dark);
            assert_eq!(observed_appearance.get(), None);
        });
        cx.run_until_parked();

        assert_eq!(observed_appearance.get(), Some(WindowAppearance::Dark));
    }

    #[gpui::test]
    fn queued_frame_callback_wakes_a_parked_render_loop(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        let test_window = cx.test_window(window.into());

        assert!(test_window.simulate_scheduled_frame());
        assert!(test_window.simulate_scheduled_frame());
        assert!(!test_window.frame_scheduled());

        cx.update_window(window.into(), |_, window, _| {
            window.active.set(true);
            window.on_next_frame(|_, _| {});
        })
        .unwrap();
        assert!(
            test_window.frame_scheduled(),
            "queuing work on a parked window must wake the render loop"
        );

        assert!(test_window.simulate_scheduled_frame());
        assert!(
            test_window.frame_scheduled(),
            "presenting the frame must await one compositor callback"
        );
        assert!(test_window.simulate_scheduled_frame());
        assert!(!test_window.frame_scheduled());
    }

    #[gpui::test]
    fn pending_presentation_wakes_a_parked_render_loop(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        let test_window = cx.test_window(window.into());

        assert!(test_window.simulate_scheduled_frame());
        assert!(test_window.simulate_scheduled_frame());
        assert!(!test_window.frame_scheduled());

        cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
            .unwrap();

        assert!(
            test_window.frame_scheduled(),
            "a rendered scene awaiting presentation must wake the render loop"
        );
    }

    #[gpui::test]
    fn reentrant_frame_request_preserves_pending_callbacks(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        let test_window = cx.test_window(window.into());
        let callback_count = Rc::new(Cell::new(0));

        cx.update_window(window.into(), |_, window, _| {
            window.active.set(true);
            let callback_count = callback_count.clone();
            window.on_next_frame(move |window, _| {
                callback_count.set(callback_count.get() + 1);
                window.on_next_frame(move |_, _| {
                    callback_count.set(callback_count.get() + 1);
                });
            });
        })
        .unwrap();

        // Win32 can deliver WM_PAINT from a nested native message loop while
        // an input listener or host call still owns the App borrow.
        let wake_count = test_window.frame_wake_count();
        cx.update(|_| {
            test_window.simulate_frame_request(RequestFrameOptions::default());
        });
        assert_eq!(callback_count.get(), 0);
        cx.update_window(window.into(), |_, window, _| {
            assert_eq!(window.next_frame_callbacks.borrow().len(), 1);
        })
        .unwrap();
        assert!(
            test_window.frame_wake_count() > wake_count,
            "a deferred frame callback must wake the frame source for a retry"
        );

        test_window.simulate_frame_request(RequestFrameOptions::default());
        assert_eq!(callback_count.get(), 1);
        test_window.simulate_frame_request(RequestFrameOptions::default());
        assert_eq!(callback_count.get(), 2);
        test_window.simulate_frame_request(RequestFrameOptions::default());
        assert_eq!(callback_count.get(), 2);
    }

    #[gpui::test]
    fn callback_queued_during_a_frame_requests_a_follow_up(cx: &mut TestAppContext) {
        let window = cx.add_window(|_, _| Empty);
        let test_window = cx.test_window(window.into());

        let callback_ran = Rc::new(Cell::new(false));
        cx.update_window(window.into(), |_, window, _| {
            // Inactive windows are frame-rate throttled, which would defer the
            // ticks this test drives manually.
            window.active.set(true);
            let callback_ran = callback_ran.clone();
            window.on_next_frame(move |window, _| {
                window.on_next_frame(move |_, _| callback_ran.set(true));
            });
        })
        .unwrap();

        assert!(test_window.simulate_scheduled_frame());
        assert!(!callback_ran.get());
        assert!(
            test_window.frame_scheduled(),
            "a callback queued mid-frame must schedule a follow-up before the loop parks"
        );

        assert!(test_window.simulate_scheduled_frame());
        assert!(callback_ran.get());
    }

    struct RootView {
        explicit_size: bool,
        child_bounds: Rc<Cell<Bounds<Pixels>>>,
    }

    impl Render for RootView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let child_bounds = self.child_bounds.clone();
            let root = div().flex().flex_col().child(
                canvas(
                    move |bounds, _, _| child_bounds.set(bounds),
                    |_, _, _, _| {},
                )
                .size_full(),
            );
            if self.explicit_size {
                root.w(px(300.)).h(px(200.))
            } else {
                root
            }
        }
    }

    #[test]
    fn desktop_drag_returns_only_an_operation_the_source_offered() {
        use crate::{DragOffer, DropOperation, FileDropEvent, Modifiers, PlatformInput};
        let mut cx = TestAppContext::single();
        let window = cx.add_window(|_, _| RootView {
            explicit_size: false,
            child_bounds: Rc::new(Cell::new(Bounds::default())),
        });
        window
            .update(&mut cx, |_, window, cx| {
                window.set_external_drop_handler(|_, offer, _, _| {
                    if offer.modifiers.control {
                        DropOperation::Move
                    } else {
                        DropOperation::Copy
                    }
                });
                for (control, expected) in
                    [(false, DropOperation::Copy), (true, DropOperation::None)]
                {
                    let event = PlatformInput::ExternalDrop(
                        FileDropEvent::Pending {
                            position: Default::default(),
                        },
                        DragOffer {
                            allowed: DropOperation::Copy as u8,
                            modifiers: Modifiers {
                                control,
                                ..Default::default()
                            },
                            strings: Vec::new(),
                        },
                    );
                    let result = window.dispatch_event(event, cx);
                    assert_eq!(result.drop_operation, Some(expected));
                    assert!(!result.propagate);
                }
            })
            .unwrap();
    }

    #[test]
    fn auto_sized_window_root_fills_the_window() {
        let mut cx = TestAppContext::single();
        let child_bounds = Rc::new(Cell::new(Bounds::default()));
        let window = cx.add_window({
            let child_bounds = child_bounds.clone();
            move |_, _| RootView {
                explicit_size: false,
                child_bounds,
            }
        });

        let viewport_size = cx
            .update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                window.viewport_size()
            })
            .unwrap();

        assert_eq!(child_bounds.get().size, viewport_size);
    }

    #[test]
    fn explicitly_sized_window_root_keeps_its_size() {
        let mut cx = TestAppContext::single();
        let child_bounds = Rc::new(Cell::new(Bounds::default()));
        let window = cx.add_window({
            let child_bounds = child_bounds.clone();
            move |_, _| RootView {
                explicit_size: true,
                child_bounds,
            }
        });

        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .unwrap();

        assert_eq!(child_bounds.get().size, size(px(300.), px(200.)));
    }

    struct FileDragView {
        path: PathBuf,
        observed_drag_moves: Rc<RefCell<Vec<Point<Pixels>>>>,
        observed_drops: Rc<RefCell<Vec<PathBuf>>>,
    }

    struct FileDropExitView(Rc<Cell<usize>>);

    impl Render for FileDropExitView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().on_file_drop_exit({
                let observed_file_drop_exit = self.0.clone();
                move |_, _, _| observed_file_drop_exit.set(observed_file_drop_exit.get() + 1)
            })
        }
    }

    impl Render for FileDragView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .id("file-drag")
                .size_full()
                .on_drag(self.path.clone(), |_, _, _, cx| cx.new(|_| Empty))
                .external_drag_payload(|path: &PathBuf, _, _| {
                    Some(ExternalDragPayload::Files(FileDragPaths::new([(
                        path.clone(),
                        true,
                    )])))
                })
                .on_drag_move({
                    let observed_drag_moves = self.observed_drag_moves.clone();
                    move |event: &DragMoveEvent<PathBuf>, _, _| {
                        observed_drag_moves.borrow_mut().push(event.event.position);
                    }
                })
                .on_drop({
                    let observed_drops = self.observed_drops.clone();
                    move |path: &PathBuf, _, _| observed_drops.borrow_mut().push(path.clone())
                })
        }
    }

    #[gpui::test]
    fn drag_starts_outside_the_platform_threshold(cx: &mut TestAppContext) {
        cx.set_drag_threshold(size(px(7.), px(3.)));
        let (_, cx) = cx.add_window_view(|_, _| FileDragView {
            path: PathBuf::from("file"),
            observed_drag_moves: Default::default(),
            observed_drops: Default::default(),
        });
        for beyond in [point(px(12.), px(20.)), point(px(20.), px(24.))] {
            cx.update(|window, cx| window.draw(cx).clear(cx));
            cx.simulate_mouse_down(
                point(px(20.), px(20.)),
                MouseButton::Left,
                Default::default(),
            );
            cx.simulate_mouse_move(
                point(px(13.), px(23.)),
                MouseButton::Left,
                Default::default(),
            );
            assert!(!cx.update(|_, cx| cx.has_active_drag()));
            cx.simulate_mouse_move(beyond, MouseButton::Left, Default::default());
            assert!(cx.update(|_, cx| cx.has_active_drag()));
            cx.simulate_mouse_up(beyond, MouseButton::Left, Default::default());
        }
    }

    #[gpui::test]
    fn first_move_onto_a_covering_window_promotes_the_file_drag(cx: &mut TestAppContext) {
        let path = PathBuf::from("folder");
        let (_, cx) = cx.add_window_view(|_, _| FileDragView {
            path: path.clone(),
            observed_drag_moves: Default::default(),
            observed_drops: Default::default(),
        });
        let handle = cx.update(|window, cx| {
            window.draw(cx).clear(cx);
            window.window_handle()
        });
        let platform_window = cx.test_window(handle);
        platform_window.set_start_external_drag_result(true);
        cx.simulate_mouse_down(
            point(px(10.), px(10.)),
            MouseButton::Left,
            Default::default(),
        );
        platform_window.set_external_drag_point_covered(true);
        cx.simulate_mouse_move(
            point(px(30.), px(10.)),
            MouseButton::Left,
            Default::default(),
        );
        assert_eq!(platform_window.external_drag_files(), [(path, true)]);
        assert!(!cx.update(|_, cx| cx.has_active_drag()));
    }

    #[gpui::test]
    fn file_drag_is_promoted_once_and_restored_in_source_window(cx: &mut TestAppContext) {
        struct Drag {
            window: AnyWindowHandle,
            observed_drag_moves: Rc<RefCell<Vec<Point<Pixels>>>>,
            observed_drops: Rc<RefCell<Vec<PathBuf>>>,
        }

        fn start_drag(cx: &mut TestAppContext, path: PathBuf, platform_result: bool) -> Drag {
            let observed_drag_moves = Rc::new(RefCell::new(Vec::new()));
            let observed_drops = Rc::new(RefCell::new(Vec::new()));
            let window: AnyWindowHandle = cx
                .add_window({
                    let observed_drag_moves = observed_drag_moves.clone();
                    let observed_drops = observed_drops.clone();
                    move |_, _| FileDragView {
                        path,
                        observed_drag_moves,
                        observed_drops,
                    }
                })
                .into();
            cx.test_window(window)
                .set_start_external_drag_result(platform_result);

            let update_result = cx.update_window(window, |_, window, cx| {
                window.draw(cx).clear(cx);
                window.dispatch_event(
                    MouseDownEvent {
                        position: point(px(10.), px(10.)),
                        button: MouseButton::Left,
                        modifiers: Default::default(),
                        click_count: 1,
                        first_mouse: false,
                    }
                    .to_platform_input(),
                    cx,
                );
                window.dispatch_event(
                    MouseMoveEvent {
                        position: point(px(20.), px(20.)),
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Default::default(),
                    }
                    .to_platform_input(),
                    cx,
                );
                assert!(cx.active_drag.is_some());
            });
            assert!(
                update_result.is_ok(),
                "failed to start drag: {update_result:?}"
            );

            assert!(cx.test_window(window).external_drag_files().is_empty());
            Drag {
                window,
                observed_drag_moves,
                observed_drops,
            }
        }

        let successful_path = PathBuf::from("/tmp/successful-drag");
        let successful = start_drag(cx, successful_path.clone(), true);
        let outside_position = point(px(-1.), px(20.));
        let covered_position = point(px(21.), px(20.));
        cx.test_window(successful.window)
            .set_external_drag_point_covered(true);
        let update_result = cx.update_window(successful.window, |_, window, cx| {
            window.dispatch_event(
                MouseMoveEvent {
                    position: covered_position,
                    pressed_button: Some(MouseButton::Left),
                    modifiers: Default::default(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(cx.active_drag.is_none());
        });
        assert!(
            update_result.is_ok(),
            "failed to promote drag: {update_result:?}"
        );
        assert_eq!(
            cx.test_window(successful.window).external_drag_files(),
            [(successful_path.clone(), true)]
        );
        // Views must still see the move that leaves the window, otherwise they never learn to tear
        // down the drag state they built up while the pointer was inside.
        assert_eq!(
            successful.observed_drag_moves.borrow().last(),
            Some(&covered_position)
        );

        let first_destination_exit_count = Rc::new(Cell::new(0));
        let first_destination: AnyWindowHandle = cx
            .add_window({
                let first_destination_exit_count = first_destination_exit_count.clone();
                move |_, _| FileDropExitView(first_destination_exit_count)
            })
            .into();
        let second_destination_exit_count = Rc::new(Cell::new(0));
        let second_destination: AnyWindowHandle = cx
            .add_window({
                let second_destination_exit_count = second_destination_exit_count.clone();
                move |_, _| FileDropExitView(second_destination_exit_count)
            })
            .into();
        let reentry_position = point(px(30.), px(30.));
        let external_paths = || ExternalPaths([successful_path.clone()].into_iter().collect());
        let update_result = cx.update_window(first_destination, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag
                    .as_ref()
                    .is_some_and(|drag| drag.value.downcast_ref::<ExternalPaths>().is_some())
            );
            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
            assert!(cx.active_drag.is_none());
            assert_eq!(first_destination_exit_count.get(), 1);
            assert_eq!(second_destination_exit_count.get(), 0);
        });
        assert!(
            update_result.is_ok(),
            "failed to handle drag in first destination window: {update_result:?}"
        );

        let update_result = cx.update_window(second_destination, |_, window, cx| {
            window.draw(cx).clear(cx);
            window.dispatch_event(
                PlatformInput::KeyDown(KeyDownEvent {
                    native: None,
                    keystroke: Keystroke::parse("down").expect("valid keystroke"),
                    is_held: false,
                    prefer_character_input: false,
                }),
                cx,
            );
            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag
                    .as_ref()
                    .is_some_and(|drag| drag.value.downcast_ref::<ExternalPaths>().is_some())
            );
            assert_eq!(first_destination_exit_count.get(), 1);
            assert_eq!(second_destination_exit_count.get(), 0);

            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
            assert!(cx.active_drag.is_none());
            assert_eq!(first_destination_exit_count.get(), 1);
            assert_eq!(second_destination_exit_count.get(), 1);
        });
        assert!(
            update_result.is_ok(),
            "failed to handle drag in second destination window: {update_result:?}"
        );

        let update_result = cx.update_window(successful.window, |_, window, cx| {
            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag
                    .as_ref()
                    .is_some_and(|drag| drag.value.downcast_ref::<PathBuf>().is_some())
            );
            assert_eq!(
                successful.observed_drag_moves.borrow().last(),
                Some(&reentry_position)
            );

            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
            assert!(cx.active_drag.is_none());

            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag
                    .as_ref()
                    .is_some_and(|drag| drag.value.downcast_ref::<PathBuf>().is_some())
            );

            window.dispatch_event(
                FileDropEvent::Submit {
                    position: reentry_position,
                }
                .to_platform_input(),
                cx,
            );
            assert_eq!(
                successful.observed_drops.borrow().as_slice(),
                std::slice::from_ref(&successful_path)
            );
            assert!(cx.active_drag.is_none());

            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
            assert!(cx.active_drag.is_none());
            window.dispatch_event(FileDropEvent::Ended.to_platform_input(), cx);
            assert!(cx.active_drag.is_none());

            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: external_paths(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag
                    .as_ref()
                    .is_some_and(|drag| drag.value.downcast_ref::<ExternalPaths>().is_some())
            );
            window.dispatch_event(FileDropEvent::Exited.to_platform_input(), cx);
        });
        assert!(
            update_result.is_ok(),
            "failed to restore drag in source window: {update_result:?}"
        );

        let cancelled_path = PathBuf::from("/tmp/cancelled-drag");
        let cancelled = start_drag(cx, cancelled_path.clone(), true);
        let update_result = cx.update_window(cancelled.window, |_, window, cx| {
            window.dispatch_event(
                MouseMoveEvent {
                    position: outside_position,
                    pressed_button: Some(MouseButton::Left),
                    modifiers: Default::default(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(cx.active_drag.is_none());

            window.dispatch_event(
                FileDropEvent::Entered {
                    position: reentry_position,
                    paths: ExternalPaths([cancelled_path].into_iter().collect()),
                }
                .to_platform_input(),
                cx,
            );
            assert!(
                cx.active_drag
                    .as_ref()
                    .is_some_and(|drag| drag.value.downcast_ref::<PathBuf>().is_some())
            );
            assert!(cx.stop_active_drag(window));
            assert!(cx.active_drag.is_none());
        });
        assert!(
            update_result.is_ok(),
            "failed to cancel restored drag: {update_result:?}"
        );
        assert!(!cx.update(|cx| cx.end_platform_drag(cancelled.window.window_id())));

        let removed_path = PathBuf::from("/tmp/removed-window-drag");
        let removed = start_drag(cx, removed_path, true);
        let removed_window_id = removed.window.window_id();
        let update_result = cx.update_window(removed.window, |_, window, cx| {
            window.dispatch_event(
                MouseMoveEvent {
                    position: outside_position,
                    pressed_button: Some(MouseButton::Left),
                    modifiers: Default::default(),
                }
                .to_platform_input(),
                cx,
            );
            assert!(cx.active_drag.is_none());
            window.remove_window();
        });
        assert!(
            update_result.is_ok(),
            "failed to remove drag source window: {update_result:?}"
        );
        assert!(!cx.update(|cx| cx.end_platform_drag(removed_window_id)));

        let failed_path = PathBuf::from("/tmp/failed-drag");
        let failed = start_drag(cx, failed_path.clone(), false);
        let update_result = cx.update_window(failed.window, |_, window, cx| {
            for x_position in [-1., -2.] {
                window.dispatch_event(
                    MouseMoveEvent {
                        position: point(px(x_position), px(20.)),
                        pressed_button: Some(MouseButton::Left),
                        modifiers: Default::default(),
                    }
                    .to_platform_input(),
                    cx,
                );
            }
            assert!(cx.active_drag.is_some());
        });
        assert!(
            update_result.is_ok(),
            "failed to retain drag after platform failure: {update_result:?}"
        );
        assert_eq!(
            cx.test_window(failed.window).external_drag_files(),
            [(failed_path, true)]
        );
    }

    struct FocusForwarder {
        a: FocusHandle,
        b: FocusHandle,
    }

    impl Render for FocusForwarder {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .size_full()
                .child(div().w(px(50.)).h(px(50.)).track_focus(&self.a))
                .child(div().w(px(50.)).h(px(50.)).track_focus(&self.b))
        }
    }

    /// When a focus listener moves focus again (e.g. a dock forwarding focus to its
    /// active panel), the resulting focus events must be dispatched without waiting
    /// for an unrelated redraw of the window.
    #[gpui::test]
    fn test_focus_moved_by_focus_listener_is_dispatched(cx: &mut TestAppContext) {
        let b_focus_count = Rc::new(Cell::new(0));
        let window = cx.add_window({
            let b_focus_count = b_focus_count.clone();
            move |window, cx| {
                let a = cx.focus_handle();
                let b = cx.focus_handle();
                cx.on_focus(&a, window, |this: &mut FocusForwarder, window, cx| {
                    let b = this.b.clone();
                    window.focus(&b, cx);
                })
                .detach();
                cx.on_focus(&b, window, move |_, _, _| {
                    b_focus_count.set(b_focus_count.get() + 1);
                })
                .detach();
                FocusForwarder { a, b }
            }
        });

        window
            .update(cx, |_, window, _| window.activate_window())
            .unwrap();
        cx.executor().run_until_parked();

        window
            .update(cx, |this, window, cx| {
                let a = this.a.clone();
                window.focus(&a, cx);
            })
            .unwrap();
        cx.executor().run_until_parked();

        window
            .update(cx, |this, window, _| {
                assert!(this.b.is_focused(window));
            })
            .unwrap();
        assert_eq!(b_focus_count.get(), 1);
    }

    #[gpui::test]
    fn claimed_touch_drag_receives_movement_and_release(cx: &mut TestAppContext) {
        let events = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let events = events.clone();
            move |_, _| TouchDragListener { events }
        });
        let touch = TouchId(1);

        dispatch_touch(window, cx, touch, TouchPhase::Started, 10.);
        dispatch_touch(window, cx, touch, TouchPhase::Moved, 30.);
        dispatch_touch(window, cx, touch, TouchPhase::Ended, 40.);

        assert_eq!(
            events.borrow().as_slice(),
            [
                (TouchPhase::Started, px(10.)),
                (TouchPhase::Moved, px(30.)),
                (TouchPhase::Ended, px(40.)),
            ]
        );
    }

    #[gpui::test]
    fn back_gesture_is_claimed_by_the_innermost_listener(cx: &mut TestAppContext) {
        let claims = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let claims = claims.clone();
            move |_, _| BackListeners { claims }
        });
        let dispatch_back = |cx: &mut TestAppContext, x: f32| {
            window
                .update(cx, |_, window, cx| {
                    window
                        .dispatch_event(
                            BackGestureEvent {
                                phase: BackGesturePhase::Started,
                                start_position: point(px(x), px(10.)),
                                progress: 0.,
                            }
                            .to_platform_input(),
                            cx,
                        )
                        .default_prevented
                })
                .unwrap()
        };
        assert!(dispatch_back(cx, 10.));
        assert!(dispatch_back(cx, 80.));
        assert!(!dispatch_back(cx, 150.));
        assert_eq!(claims.borrow().as_slice(), ["inner", "outer"]);
    }

    struct BackListeners {
        claims: Rc<RefCell<Vec<&'static str>>>,
    }

    impl Render for BackListeners {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let claim = |name: &'static str| {
                let claims = self.claims.clone();
                move |_: &BackGestureEvent, _: &mut Window, _: &mut crate::App| {
                    claims.borrow_mut().push(name)
                }
            };
            div().size_full().child(
                div()
                    .w(px(100.))
                    .h_full()
                    .on_back_gesture(claim("outer"))
                    .child(div().w(px(50.)).h_full().on_back_gesture(claim("inner"))),
            )
        }
    }

    struct TouchDragListener {
        events: Rc<RefCell<Vec<(TouchPhase, Pixels)>>>,
    }

    impl Render for TouchDragListener {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let events = self.events.clone();
            canvas(
                |_, _, _| {},
                move |_, _, window, _| {
                    window.on_mouse_event(move |event: &TouchDragEvent, phase, window, _cx| {
                        if phase != DispatchPhase::Bubble {
                            return;
                        }
                        events.borrow_mut().push((event.phase, event.position.x));
                        if event.phase == TouchPhase::Started {
                            window.prevent_default();
                        }
                    });
                },
            )
        }
    }

    #[gpui::test]
    fn long_press_is_claimed_only_when_started_prevents_default(cx: &mut TestAppContext) {
        for response in [
            LongPressResponse::PreventDefault,
            LongPressResponse::StopPropagation,
            LongPressResponse::None,
        ] {
            let phases = Rc::new(RefCell::new(Vec::new()));
            let window = cx.add_window({
                let phases = phases.clone();
                move |_, _| LongPressListener { phases, response }
            });
            dispatch_touch(window, cx, TouchId(1), TouchPhase::Started, 0.);
            cx.executor().advance_clock(Duration::from_millis(501));
            cx.executor().run_until_parked();
            window
                .update(cx, |_, window, _| {
                    assert_eq!(
                        window.long_press_capture.is_some(),
                        response == LongPressResponse::PreventDefault
                    );
                })
                .unwrap();
            dispatch_touch(window, cx, TouchId(1), TouchPhase::Moved, 2.);
            dispatch_touch(window, cx, TouchId(1), TouchPhase::Ended, 2.);
            window
                .update(cx, |_, window, _| {
                    assert!(window.long_press_capture.is_none());
                })
                .unwrap();

            let phases = phases.borrow();
            if response == LongPressResponse::PreventDefault {
                assert_eq!(
                    phases.as_slice(),
                    [TouchPhase::Started, TouchPhase::Moved, TouchPhase::Ended]
                );
            } else {
                assert_eq!(phases.as_slice(), [TouchPhase::Started]);
            }
        }
    }

    #[gpui::test]
    fn stale_default_prevention_does_not_claim_long_press(cx: &mut TestAppContext) {
        let phases = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let phases = phases.clone();
            move |_, _| LongPressListener {
                phases,
                response: LongPressResponse::None,
            }
        });
        window
            .update(cx, |_, window, _| {
                window.prevent_default();
            })
            .unwrap();

        dispatch_touch(window, cx, TouchId(1), TouchPhase::Started, 0.);
        cx.executor().advance_clock(Duration::from_millis(501));
        cx.executor().run_until_parked();
        dispatch_touch(window, cx, TouchId(1), TouchPhase::Moved, 2.);

        assert_eq!(phases.borrow().as_slice(), [TouchPhase::Started]);
    }

    #[gpui::test]
    fn resolved_touch_cancels_scheduled_long_press(cx: &mut TestAppContext) {
        for (phase, position) in [
            (TouchPhase::Ended, 0.),
            (TouchPhase::Cancelled, 0.),
            (TouchPhase::Moved, 20.),
        ] {
            let phases = Rc::new(RefCell::new(Vec::new()));
            let window = cx.add_window({
                let phases = phases.clone();
                move |_, _| LongPressListener {
                    phases,
                    response: LongPressResponse::PreventDefault,
                }
            });
            dispatch_touch(window, cx, TouchId(1), TouchPhase::Started, 0.);
            dispatch_touch(window, cx, TouchId(1), phase, position);
            cx.executor().advance_clock(Duration::from_millis(501));
            cx.executor().run_until_parked();

            assert!(phases.borrow().is_empty(), "{phase:?} allowed long press");
        }
    }

    #[gpui::test]
    fn stale_long_press_timer_cannot_affect_replacement_touch(cx: &mut TestAppContext) {
        let phases = Rc::new(RefCell::new(Vec::new()));
        let window = cx.add_window({
            let phases = phases.clone();
            move |_, _| LongPressListener {
                phases,
                response: LongPressResponse::PreventDefault,
            }
        });
        let first_touch = TouchId(1);
        dispatch_touch(window, cx, first_touch, TouchPhase::Started, 0.);
        cx.executor().advance_clock(Duration::from_millis(250));
        dispatch_touch(window, cx, first_touch, TouchPhase::Cancelled, 0.);
        dispatch_touch(window, cx, TouchId(2), TouchPhase::Started, 10.);

        cx.executor().advance_clock(Duration::from_millis(251));
        cx.executor().run_until_parked();
        assert!(phases.borrow().is_empty());

        cx.executor().advance_clock(Duration::from_millis(250));
        cx.executor().run_until_parked();
        assert_eq!(phases.borrow().as_slice(), [TouchPhase::Started]);
    }

    #[gpui::test]
    fn test_underline_exclusions_preserve_device_geometry(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let (numerator, denominator) = match window.scale_factor() {
                1.0 => (1, 1),
                1.25 => (5, 4),
                1.5 => (3, 2),
                2.0 => (2, 1),
                3.0 => (3, 1),
                scale => panic!("unexpected scale {scale}"),
            };
            let snap = |quarters: i32| {
                let scaled = quarters * numerator;
                let divisor = 4 * denominator;
                let rounded =
                    scaled.abs() / divisor + i32::from(2 * (scaled.abs() % divisor) > divisor);
                ScaledPixels((scaled.signum() * rounded) as f32)
            };
            let stroke = |quarters| {
                if quarters == 0 {
                    ScaledPixels(0.)
                } else {
                    snap(quarters).max(ScaledPixels(1.))
                }
            };

            for origin in [-101, -3, -2, -1, 0, 1, 2, 3, 101] {
                for width in [0, 1, 3, 84] {
                    for thickness in [0, 1, 4, 7] {
                        for wavy in [false, true] {
                            let style = UnderlineStyle {
                                thickness: px(thickness as f32 / 4.),
                                color: Some(hsla(0.25, 0.5, 0.75, 0.5)),
                                wavy,
                                offset: px(0.),
                            };
                            let bounds = Bounds::new(
                                point(snap(origin), snap(-origin)),
                                size(
                                    stroke(width),
                                    stroke(thickness) * if wavy { 3. } else { 1. },
                                ),
                            );
                            let origin = point(px(origin as f32 / 4.), px(-origin as f32 / 4.));
                            let width = px(width as f32 / 4.);
                            assert_eq!(window.underline_bounds(origin, width, &style), bounds);
                            let original = paint_test_underlines(window, |window| {
                                window.paint_underline(origin, width, &style);
                            })
                            .to_vec();
                            assert_eq!(original.len(), usize::from(!bounds.is_empty()));
                            if let Some(underline) = original.first() {
                                assert_eq!(underline.bounds, bounds);
                                assert_eq!(underline.thickness, stroke(thickness));
                                assert_eq!(underline.wavy, wavy.into());
                                assert_eq!(underline.color, hsla(0.25, 0.5, 0.75, 0.5));
                            }

                            let underlines = paint_test_underlines(window, |window| {
                                window.paint_underline_with_exclusions(origin, width, &style, &[]);
                            });
                            assert_eq!(underlines.len(), original.len());
                            for (actual, original) in underlines.iter().zip(&original) {
                                assert_same_underline_geometry(actual, original);
                                assert_eq!(actual.content_mask, original.content_mask);
                            }

                            let left = bounds.left().0 as i32;
                            let right = bounds.right().0 as i32;
                            let exclusions = [
                                (15, 25),
                                (3, 7),
                                (5, 10),
                                (10, 12),
                                (0, 0),
                                (4, 2),
                                (-50, -1),
                                (70, 100),
                            ]
                            .map(|(start, end)| {
                                ScaledPixels((left + start) as f32)
                                    ..ScaledPixels((left + end) as f32)
                            });
                            let underlines = paint_test_underlines(window, |window| {
                                window.paint_underline_with_exclusions(
                                    origin,
                                    width,
                                    &style,
                                    &exclusions,
                                );
                            });
                            let expected = (left..right)
                                .filter(|column| {
                                    !bounds.is_empty()
                                        && !exclusions.iter().any(|span| {
                                            span.contains(&ScaledPixels(*column as f32))
                                        })
                                })
                                .collect::<Vec<_>>();
                            assert_eq!(underline_device_columns(underlines), expected);
                            for underline in underlines {
                                assert_same_underline_geometry(underline, &original[0]);
                            }
                        }
                    }
                }
            }
        });
    }

    #[gpui::test]
    fn test_underline_exclusions_preserve_helvetica_warning_edge(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            if window.scale_factor() != 2.0 {
                return;
            }
            let style = UnderlineStyle {
                thickness: px(1.),
                color: None,
                wavy: true,
                offset: px(0.),
            };
            let origin = point(px(2.888_183_8), px(15.357_917));
            let width = px(23.848_145) - origin.x;
            let original = paint_test_underlines(window, |window| {
                window.paint_underline(origin, width, &style);
            })[0];
            assert_eq!(original.bounds.left(), ScaledPixels(6.));
            assert_eq!(original.bounds.right(), ScaledPixels(48.));
            let point_bounds = window.underline_bounds(origin, px(10.829_102), &style);
            assert_eq!(point_bounds.left(), ScaledPixels(6.));
            assert_eq!(point_bounds.right(), ScaledPixels(28.));

            let underlines = paint_test_underlines(window, |window| {
                window.paint_underline_with_exclusions(
                    origin,
                    width,
                    &style,
                    &[point_bounds.left()..point_bounds.right()],
                );
            });
            assert_eq!(underlines.len(), 1);
            assert_same_underline_geometry(&underlines[0], &original);
            assert_eq!(
                underline_device_columns(underlines),
                (28..48).collect::<Vec<_>>()
            );
        });
    }

    #[gpui::test]
    fn test_underline_exclusions_preserve_content_mask_and_opacity(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let scale = window.scale_factor();
            let original_mask = window.content_mask();
            let original_opacity = window.element_opacity();
            let mask = ContentMask::rect(Bounds::from_corners(
                point(px(4.), px(10.)),
                point(px(16.), px(12.)),
            ));
            let style = UnderlineStyle {
                thickness: px(2.),
                color: Some(hsla(0.25, 0.5, 0.75, 0.5)),
                wavy: true,
                offset: px(0.),
            };
            let origin = point(px(-1.25), px(9.25));
            let width = px(24.);
            window.with_content_mask(Some(mask), |window| {
                window.with_element_opacity(Some(0.5), |window| {
                    window.with_element_opacity(Some(0.5), |window| {
                        let original = paint_test_underlines(window, |window| {
                            window.paint_underline(origin, width, &style);
                        })[0];
                        assert_eq!(original.color, hsla(0.25, 0.5, 0.75, 0.125));
                        let underlines = paint_test_underlines(window, |window| {
                            window.paint_underline_with_exclusions(
                                origin,
                                width,
                                &style,
                                &[ScaledPixels(6. * scale)..ScaledPixels(8. * scale)],
                            );
                        });
                        assert_eq!(underlines.len(), 2);
                        let expected = [(4. * scale, 6. * scale), (8. * scale, 16. * scale)].map(
                            |(left, right)| {
                                Bounds::from_corners(
                                    point(ScaledPixels(left), ScaledPixels((10. * scale).floor())),
                                    point(ScaledPixels(right), ScaledPixels((12. * scale).ceil())),
                                )
                            },
                        );
                        assert_eq!(
                            underlines
                                .iter()
                                .map(|underline| underline.content_mask.bounds)
                                .collect::<Vec<_>>(),
                            expected
                        );
                        for underline in underlines {
                            assert_same_underline_geometry(underline, &original);
                        }
                    });
                });
            });
            assert_eq!(window.content_mask(), original_mask);
            assert_eq!(window.element_opacity(), original_opacity);
        });
    }

    #[gpui::test]
    fn test_underline_exclusions_adversarial_permutations(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let style = UnderlineStyle {
                thickness: px(1.),
                color: None,
                wavy: true,
                offset: px(0.),
            };
            let origin = point(px(-4.), px(-1.));
            let width = px(8.);
            let left = (-4. * window.scale_factor()) as i32;
            let right = (4. * window.scale_factor()) as i32;
            let endpoints = [-16, -8, -1, 0, 1, 8, 16];
            for first_start in endpoints {
                for first_end in endpoints {
                    for second_start in endpoints {
                        for second_end in endpoints {
                            let exclusions = [first_start..first_end, second_start..second_end];
                            let expected = (left..right)
                                .filter(|column| {
                                    !exclusions.iter().any(|span| span.contains(column))
                                })
                                .collect::<Vec<_>>();
                            let exclusions = exclusions.map(|span| {
                                ScaledPixels(span.start as f32)..ScaledPixels(span.end as f32)
                            });
                            let underlines = paint_test_underlines(window, |window| {
                                window.paint_underline_with_exclusions(
                                    origin,
                                    width,
                                    &style,
                                    &exclusions,
                                );
                            });
                            assert_eq!(
                                underline_device_columns(underlines),
                                expected,
                                "{exclusions:?}"
                            );
                        }
                    }
                }
            }
        });
    }

    #[gpui::test]
    fn test_empty_content_masks_remain_empty_when_snapped(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let viewport = ContentMask::rect(Bounds::from_corners(
                point(px(20.), px(20.)),
                point(px(100.), px(100.)),
            ));
            for fraction in [0., 0.25, 0.5, 0.75] {
                for bounds in [
                    Bounds::new(point(px(30.), px(120. + fraction)), size(px(40.), px(20.))),
                    Bounds::new(point(px(120. + fraction), px(30.)), size(px(20.), px(40.))),
                    Bounds::new(
                        point(px(120. + fraction), px(120. + fraction)),
                        size(px(20.), px(20.)),
                    ),
                    Bounds::new(
                        point(px(30. + fraction), px(40. + fraction)),
                        size(px(0.), px(20.)),
                    ),
                    Bounds::new(
                        point(px(30. + fraction), px(40. + fraction)),
                        size(px(20.), px(0.)),
                    ),
                ] {
                    window.with_content_mask(Some(viewport), |window| {
                        window.with_content_mask(Some(ContentMask::rect(bounds)), |window| {
                            assert!(window.content_mask().bounds.is_empty());
                            assert!(
                                window.snapped_content_mask().bounds.is_empty(),
                                "scale={}, bounds={bounds:?}",
                                window.scale_factor(),
                            );
                            let count = window.next_frame.scene.len();
                            window.paint_quad(crate::fill(bounds, crate::red()));
                            window.paint_quad(crate::outline(
                                bounds,
                                crate::red(),
                                Default::default(),
                            ));
                            assert_eq!(window.next_frame.scene.len(), count);
                        });
                    });
                }
            }
        });
    }

    #[gpui::test]
    fn test_nonempty_content_masks_keep_covering_fractional_edges(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let bounds = Bounds::new(point(px(30.25), px(40.25)), size(px(0.125), px(0.125)));
            window.with_content_mask(Some(ContentMask::rect(bounds)), |window| {
                let snapped = window.snapped_content_mask().bounds;
                let scale = window.scale_factor();
                assert_eq!(snapped, window.cover_bounds(bounds));
                assert!(!snapped.is_empty());
                assert_eq!(snapped.left().0, (30.25 * scale).floor());
                assert_eq!(snapped.top().0, (40.25 * scale).floor());
                assert_eq!(snapped.right().0, (30.375 * scale).ceil());
                assert_eq!(snapped.bottom().0, (40.375 * scale).ceil());
            });
        });
    }

    #[gpui::test]
    fn test_empty_shadow_bounds_are_not_painted(cx: &mut TestAppContext) {
        test_paint_at_scales(cx, |window| {
            let shadow = crate::BoxShadow::new(px(0.25), px(0.5), crate::red()).blur_radius(px(4.));
            for origin in [point(px(30.25), px(40.25)), point(px(-30.25), px(-40.25))] {
                for size in [
                    size(px(20.), px(0.)),
                    size(px(0.), px(20.)),
                    size(px(0.), px(0.)),
                ] {
                    let bounds = Bounds::new(origin, size);
                    let count = window.next_frame.scene.len();
                    window.paint_drop_shadows(
                        bounds,
                        Default::default(),
                        std::slice::from_ref(&shadow),
                    );
                    assert_eq!(
                        window.next_frame.scene.len(),
                        count,
                        "scale={}, bounds={bounds:?}",
                        window.scale_factor()
                    );
                    assert!(window.cover_bounds(bounds).is_empty());
                }
            }
            let bounds = Bounds::new(point(px(30.25), px(40.25)), size(px(20.), px(20.)));
            let collapsed_shadow = shadow.clone().spread_radius(px(-10.));
            let shape_bounds =
                (bounds + collapsed_shadow.offset).dilate(collapsed_shadow.spread_radius);
            let count = window.next_frame.scene.len();
            window.paint_drop_shadows(bounds, Default::default(), &[collapsed_shadow]);
            assert_eq!(window.next_frame.scene.len(), count);
            assert!(window.cover_bounds(shape_bounds).is_empty());

            window.paint_drop_shadows(bounds, Default::default(), &[shadow]);
            assert_eq!(window.next_frame.scene.len(), count + 1);
        });
    }

    #[gpui::test]
    fn test_collapsed_inset_shadow_hole_is_an_empty_point_on_the_pixel_grid(
        cx: &mut TestAppContext,
    ) {
        test_paint_at_scales(cx, |window| {
            let bounds = Bounds::new(point(px(30.25), px(40.25)), size(px(20.), px(20.)));
            for blur_radius in [px(0.), px(4.)] {
                for spread_radius in [px(10.), px(12.3), px(15.), px(30.)] {
                    let shadow = crate::BoxShadow::new(px(0.), px(0.), crate::red())
                        .blur_radius(blur_radius)
                        .spread_radius(spread_radius)
                        .inset();
                    window.next_frame.scene.clear();
                    window.paint_inset_shadows(bounds, Default::default(), &[shadow]);
                    let shadows = &window.next_frame.scene.shadows;
                    assert_eq!(shadows.len(), 1);
                    let hole = shadows[0].shape_bounds;
                    let message = format!(
                        "scale={}, blur={blur_radius:?}, spread={spread_radius:?}, hole={hole:?}",
                        window.scale_factor()
                    );
                    assert_eq!(hole.size, crate::Size::default(), "{message}");
                    assert_eq!(hole.origin.x.0.fract(), 0., "{message}");
                    assert_eq!(hole.origin.y.0.fract(), 0., "{message}");
                }
            }
        });
    }

    struct PaintTestView(Rc<dyn Fn(&mut Window)>);

    impl Render for PaintTestView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let paint = self.0.clone();
            canvas(
                |_, _, _| {},
                move |_, _, window, _| {
                    window
                        .content_mask_stack
                        .push(ContentMask::rect(Bounds::from_corners(
                            point(px(-1000.), px(-1000.)),
                            point(px(1000.), px(1000.)),
                        )));
                    paint(window);
                    window.content_mask_stack.pop();
                },
            )
            .size_full()
        }
    }

    fn test_paint_at_scales(cx: &mut TestAppContext, paint: impl Fn(&mut Window) + 'static) {
        let window = cx.add_window(move |_, _| PaintTestView(Rc::new(paint)));
        for scale in [1., 1.25, 1.5, 2., 3.] {
            cx.simulate_window_scale_factor_change(window.into(), scale);
            cx.update_window(window.into(), |_, window, cx| window.draw(cx).clear(cx))
                .unwrap();
        }
    }

    #[derive(Clone, Copy, PartialEq)]
    enum LongPressResponse {
        PreventDefault,
        StopPropagation,
        None,
    }

    struct LongPressListener {
        phases: Rc<RefCell<Vec<TouchPhase>>>,
        response: LongPressResponse,
    }

    impl Render for LongPressListener {
        fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            let entity = cx.entity();
            let phases = self.phases.clone();
            let response = self.response;
            canvas(
                |_, _, _| {},
                move |_, _, window, _| {
                    window.on_mouse_event(move |event: &LongPressEvent, phase, window, cx| {
                        if phase != DispatchPhase::Bubble {
                            return;
                        }
                        phases.borrow_mut().push(event.phase);
                        match response {
                            LongPressResponse::PreventDefault => {
                                window.capture_long_press(&entity);
                                window.prevent_default();
                            }
                            LongPressResponse::StopPropagation => cx.stop_propagation(),
                            LongPressResponse::None => {}
                        }
                    });
                },
            )
        }
    }

    fn paint_test_underlines(window: &mut Window, paint: impl FnOnce(&mut Window)) -> &[Underline] {
        window.next_frame.scene.clear();
        paint(window);
        &window.next_frame.scene.underlines
    }

    fn assert_same_underline_geometry(actual: &Underline, expected: &Underline) {
        assert_eq!(actual.bounds, expected.bounds);
        assert_eq!(actual.thickness, expected.thickness);
        assert_eq!(actual.wavy, expected.wavy);
        assert_eq!(actual.color, expected.color);
        assert_eq!(actual.pad, expected.pad);
    }

    fn underline_device_columns(underlines: &[Underline]) -> Vec<i32> {
        underlines
            .iter()
            .flat_map(|underline| {
                let bounds = underline.bounds.intersect(&underline.content_mask.bounds);
                bounds.left().0 as i32..bounds.right().0 as i32
            })
            .collect()
    }

    actions!(window_test, [StandaloneModifierAction]);

    struct StandaloneModifierView {
        focus_handle: FocusHandle,
        action_count: usize,
    }

    impl Render for StandaloneModifierView {
        fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            div()
                .key_context("StandaloneModifier")
                .track_focus(&self.focus_handle)
                .on_action(cx.listener(|this, _: &StandaloneModifierAction, _, _| {
                    this.action_count += 1;
                }))
        }
    }

    #[gpui::test]
    fn test_standalone_modifier_sequence_timeout_and_recovery(cx: &mut TestAppContext) {
        use crate::{KeyBinding, Modifiers};

        cx.update(|cx| {
            cx.bind_keys([KeyBinding::new(
                "shift shift",
                StandaloneModifierAction,
                Some("StandaloneModifier"),
            )]);
        });
        let (view, cx) = cx.add_window_view(|window, cx| {
            let focus_handle = cx.focus_handle();
            window.focus(&focus_handle, cx);
            StandaloneModifierView {
                focus_handle,
                action_count: 0,
            }
        });
        let shift = Modifiers {
            shift: true,
            ..Modifiers::default()
        };
        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.update(|window, _| {
            assert_eq!(
                window.pending_input_keystrokes(),
                Some([Keystroke::parse("shift").expect("valid keystroke")].as_slice())
            );
        });
        cx.background_executor.advance_clock(Duration::from_secs(2));
        cx.run_until_parked();
        cx.update(|window, cx| {
            assert!(!window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 0);
        });

        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.update(|window, cx| {
            assert!(window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 0);
        });

        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.update(|window, cx| {
            assert!(!window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 1);
        });
    }

    #[gpui::test]
    fn test_standalone_modifier_sequence_dispatches_before_timeout(cx: &mut TestAppContext) {
        use crate::{KeyBinding, Modifiers};

        cx.update(|cx| {
            cx.bind_keys([KeyBinding::new(
                "shift shift",
                StandaloneModifierAction,
                Some("StandaloneModifier"),
            )]);
        });
        let (view, cx) = cx.add_window_view(|window, cx| {
            let focus_handle = cx.focus_handle();
            window.focus(&focus_handle, cx);
            StandaloneModifierView {
                focus_handle,
                action_count: 0,
            }
        });
        let shift = Modifiers {
            shift: true,
            ..Modifiers::default()
        };
        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.background_executor
            .advance_clock(Duration::from_millis(500));
        cx.update(|window, cx| {
            assert!(window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 0);
        });
        cx.simulate_modifiers_change(shift);
        cx.simulate_modifiers_change(Modifiers::default());
        cx.update(|window, cx| {
            assert!(!window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 1);
        });
        cx.background_executor.advance_clock(Duration::from_secs(2));
        cx.run_until_parked();
        cx.update(|window, cx| {
            assert!(!window.has_pending_keystrokes());
            assert_eq!(view.read(cx).action_count, 1);
        });
    }

    fn dispatch_touch<T: 'static>(
        window: crate::WindowHandle<T>,
        cx: &mut TestAppContext,
        id: TouchId,
        phase: TouchPhase,
        x: f32,
    ) {
        window
            .update(cx, |_, window, cx| {
                window.dispatch_event(
                    TouchEvent {
                        id,
                        phase,
                        position: point(px(x), px(0.)),
                        predicted_position: None,
                        force: None,
                        size: None,
                        orientation: None,
                    }
                    .to_platform_input(),
                    cx,
                );
            })
            .unwrap();
    }

    #[gpui::test]
    fn cached_view_follows_inherited_opacity(cx: &mut TestAppContext) {
        struct Child {
            renders: usize,
        }

        impl Render for Child {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders += 1;
                div().size_full().bg(crate::rgb(0xff0000))
            }
        }

        struct Root {
            opacity: f32,
            width: Pixels,
            child: crate::Entity<Child>,
        }

        impl Render for Root {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .w(self.width)
                    .h(px(200.))
                    .opacity(self.opacity)
                    .hover(|style| style.opacity(1.))
                    .child(
                        self.child
                            .clone()
                            .cached(crate::StyleRefinement::default().size(px(100.))),
                    )
            }
        }

        /// Updates the root, draws until no more frames are requested, and returns the
        /// child's painted alpha and how many times it has rendered.
        fn update_and_draw(
            window: crate::WindowHandle<Root>,
            child: &crate::Entity<Child>,
            cx: &mut TestAppContext,
            update: impl FnOnce(&mut Root, &mut Window, &mut Context<Root>),
        ) -> (f32, usize) {
            window
                .update(cx, |root, window, cx| {
                    update(root, window, cx);
                    cx.notify();
                })
                .expect("update root");
            for _ in 0..3 {
                let (alpha, renders, requested_frames) = cx
                    .update_window(window.into(), |_, window, cx| {
                        window.draw(cx).clear(cx);
                        let quads = &window.rendered_frame.scene.quads;
                        assert_eq!(quads.len(), 1);
                        let alpha = quads.first().expect("child quad").background.solid.a;
                        (
                            alpha,
                            child.read(cx).renders,
                            window.simulate_next_frame(cx),
                        )
                    })
                    .expect("draw window");
                if requested_frames == 0 {
                    return (alpha, renders);
                }
            }
            panic!("cached child kept requesting frames");
        }

        let child = cx.new(|_| Child { renders: 0 });
        let window = cx.add_window(|_, _| Root {
            opacity: 1.,
            width: px(200.),
            child: child.clone(),
        });
        let outside = point(px(500.), px(500.));
        let inside = point(px(50.), px(50.));
        let beside = point(px(250.), px(50.));

        // Changing the wrapper's opacity redraws the child; unchanged opacity reuses it.
        let move_outside = |_: &mut Root, window: &mut Window, cx: &mut Context<Root>| {
            window.simulate_mouse_move(outside, cx)
        };
        assert_eq!(update_and_draw(window, &child, cx, move_outside), (1., 1));
        assert_eq!(update_and_draw(window, &child, cx, |_, _, _| {}), (1., 1));
        let fade = |root: &mut Root, _: &mut Window, _: &mut Context<Root>| root.opacity = 0.5;
        assert_eq!(update_and_draw(window, &child, cx, fade), (0.5, 2));
        assert_eq!(update_and_draw(window, &child, cx, |_, _, _| {}), (0.5, 2));

        // Hover opacity applies when the mouse enters and leaves.
        let move_inside = |_: &mut Root, window: &mut Window, cx: &mut Context<Root>| {
            window.simulate_mouse_move(inside, cx)
        };
        assert_eq!(update_and_draw(window, &child, cx, move_inside).0, 1.);
        let move_beside = |_: &mut Root, window: &mut Window, cx: &mut Context<Root>| {
            window.simulate_mouse_move(beside, cx)
        };
        assert_eq!(update_and_draw(window, &child, cx, move_beside).0, 0.5);

        // Widening the wrapper puts it under a still mouse, so only paint's hit test sees
        // the hover.
        let widen = |root: &mut Root, _: &mut Window, _: &mut Context<Root>| root.width = px(300.);
        assert_eq!(update_and_draw(window, &child, cx, widen).0, 1.);
    }

    #[gpui::test]
    fn cancelled_release_disarms_click_and_drag(cx: &mut TestAppContext) {
        use crate::VisualContext as _;

        #[derive(Default)]
        struct Target {
            clicks: usize,
            cancellations: usize,
        }

        impl Render for Target {
            fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
                div()
                    .id("target")
                    .size_full()
                    .on_click(cx.listener(|target, _, _, _| target.clicks += 1))
                    .on_mouse_up_out(
                        MouseButton::Left,
                        cx.listener(|target, up: &MouseUpEvent, _, _| {
                            if up.click_count == 0 {
                                target.cancellations += 1;
                            }
                        }),
                    )
                    .on_drag((), |_, _, _, cx| cx.new(|_| Empty))
                    .on_drop(|_: &(), _, _| panic!("cancelled drag was dropped"))
            }
        }

        let (target, cx) = cx.add_window_view(|_, _| Target::default());
        let at = point(px(10.), px(10.));
        let moved = point(px(40.), px(10.));
        let cancelled = MouseUpEvent {
            position: at,
            click_count: 0,
            ..Default::default()
        };
        cx.simulate_mouse_down(at, MouseButton::Left, Default::default());
        let mut platform_window = cx.test_window(cx.window_handle());
        let executor = cx.executor();
        cx.update(|_, _| {
            platform_window.simulate_input(PlatformInput::MouseUp(cancelled.clone()));
            executor.run_until_parked();
        });
        executor.advance_clock(Duration::from_millis(16));
        executor.run_until_parked();
        cx.update(|_, cx| assert_eq!(target.read(cx).cancellations, 1));
        cx.simulate_mouse_move(moved, None, Default::default());
        cx.update(|_, cx| {
            assert!(!cx.has_active_drag());
            assert_eq!(target.read(cx).clicks, 0);
        });
        cx.simulate_mouse_down(at, MouseButton::Left, Default::default());
        cx.simulate_mouse_move(moved, MouseButton::Left, Default::default());
        cx.update(|_, cx| assert!(cx.has_active_drag()));
        cx.simulate_event(cancelled);
        cx.update(|_, cx| assert!(!cx.has_active_drag()));
        cx.simulate_click(at, Default::default());
        cx.update(|_, cx| assert_eq!(target.read(cx).clicks, 1));
    }

    #[gpui::test]
    fn test_drag_cursor_applies_before_next_paint(cx: &mut TestAppContext) {
        struct ResizeHandle;

        impl Render for ResizeHandle {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size_full().cursor_text().child(
                    div()
                        .id("resize-handle")
                        .w(px(4.))
                        .h_full()
                        .cursor_col_resize()
                        .on_drag((), |_, _, _, cx| cx.new(|_| Empty)),
                )
            }
        }

        let window = cx.add_window(|_, _| ResizeHandle);
        let handle_position = point(px(1.), px(10.));
        let drag_position = point(px(20.), px(10.));
        let cursor_observer = cx.clone();

        let update_result = cx.update_window(window.into(), |_, window, cx| {
            window.hovered.set(true);
            window.active.set(true);
            window.draw(cx).clear(cx);
            window.dispatch_event(
                MouseMoveEvent {
                    position: handle_position,
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
            window.dispatch_event(
                MouseDownEvent {
                    position: handle_position,
                    button: MouseButton::Left,
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
            window.dispatch_event(
                MouseMoveEvent {
                    position: drag_position,
                    pressed_button: Some(MouseButton::Left),
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
            assert!(cx.has_active_drag());
            // Asserted here because leaving this update flushes effects, which paints a frame.
            assert_eq!(
                cursor_observer.test_platform().cursor_style(),
                CursorStyle::ResizeColumn
            );

            window.draw(cx).clear(cx);
            window.dispatch_event(
                MouseUpEvent {
                    position: drag_position,
                    button: MouseButton::Left,
                    ..Default::default()
                }
                .to_platform_input(),
                cx,
            );
            window.draw(cx).clear(cx);
        });
        assert!(
            update_result.is_ok(),
            "failed to run drag: {update_result:?}"
        );
        assert_eq!(
            cursor_observer.test_platform().cursor_style(),
            CursorStyle::IBeam
        );
    }
}

#[cfg(all(test, any(feature = "inspector", debug_assertions)))]
mod inspector_tests {
    use super::*;
    use crate::{
        DivInspectorState, InspectorElementId, MouseDownEvent, StyleRefinement, TestAppContext, div,
    };

    #[gpui::test]
    fn inspector_only_tracks_its_open_window(cx: &mut TestAppContext) {
        let windows = [
            cx.add_window(|_, cx| InspectorTestRoot {
                child: cx.new(|_| InspectorTestView::default()),
            }),
            cx.add_window(|_, cx| InspectorTestRoot {
                child: cx.new(|_| InspectorTestView::default()),
            }),
        ];
        for window in windows {
            assert_closed_inspector(window.into(), cx);
        }
        for _ in 0..2 {
            cx.update_window(windows[0].into(), |root, window, cx| {
                let root = root.downcast::<InspectorTestRoot>().expect("test root");
                let child_widths = root.read(cx).child.read(cx).child_widths.clone();
                window.toggle_inspector(cx);
                window.draw(cx).clear(cx);
                assert_eq!(child_widths.borrow().as_slice(), &[px(10.); 3]);
                let path = window
                    .rendered_frame
                    .next_inspector_instance_ids
                    .iter()
                    .find_map(|(path, count)| (*count == 3).then(|| path.clone()))
                    .expect("anonymous siblings share an inspector path");
                let selected_id = InspectorElementId {
                    path,
                    instance_id: 1,
                };
                let position = window
                    .rendered_frame
                    .hitboxes
                    .iter()
                    .find(|hitbox| {
                        window.rendered_frame.inspector_hitboxes.get(&hitbox.id)
                            == Some(&selected_id)
                    })
                    .expect("middle sibling is pickable")
                    .bounds
                    .center();
                window.simulate_mouse_move(position, cx);
                window.dispatch_event(
                    PlatformInput::MouseDown(MouseDownEvent {
                        position,
                        button: MouseButton::Left,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                        first_mouse: false,
                    }),
                    cx,
                );
                window.dispatch_event(
                    PlatformInput::MouseUp(MouseUpEvent {
                        position,
                        button: MouseButton::Left,
                        modifiers: Modifiers::default(),
                        click_count: 1,
                    }),
                    cx,
                );
                assert!(!window.is_inspector_picking(cx));
                assert_eq!(
                    window
                        .inspector
                        .as_ref()
                        .expect("open inspector")
                        .read(cx)
                        .active_element_id(),
                    Some(&selected_id)
                );
                window.draw(cx).clear(cx);
                window.with_inspector_state::<DivInspectorState, _>(
                    Some(&selected_id),
                    cx,
                    |state, _| {
                        let state = state.as_mut().expect("selected div has style state");
                        assert_eq!(
                            state.base_style.size.width,
                            Some(crate::Length::from(px(10.)))
                        );
                        state.base_style.size.width = Some(crate::Length::from(px(25.)));
                    },
                );
                window.refresh();
                window.draw(cx).clear(cx);
                assert_eq!(
                    child_widths.borrow().as_slice(),
                    &[px(10.), px(25.), px(10.)]
                );
            })
            .expect("pick and edit a cached child");
            assert_closed_inspector(windows[1].into(), cx);
            windows[0]
                .update(cx, |_, window, cx| window.toggle_inspector(cx))
                .expect("close inspector");
            assert_closed_inspector(windows[0].into(), cx);
        }
    }

    struct InspectorTestRoot {
        child: Entity<InspectorTestView>,
    }

    impl Render for InspectorTestRoot {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            self.child
                .clone()
                .cached(StyleRefinement::default().size(px(100.)))
        }
    }

    #[derive(Default)]
    struct InspectorTestView {
        child_widths: Rc<RefCell<Vec<Pixels>>>,
    }

    impl Render for InspectorTestView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let child_widths = self.child_widths.clone();
            div()
                .on_children_prepainted(move |bounds, _, _| {
                    *child_widths.borrow_mut() =
                        bounds.iter().map(|bounds| bounds.size.width).collect();
                })
                .with_dynamic_prepaint_order(|_, _| SmallVec::from_iter([2, 0, 1]))
                .id("inspector-root")
                .flex()
                .children((0..3).map(|_| div().size(px(10.)).flex_shrink_0()))
        }
    }

    fn assert_closed_inspector(window: AnyWindowHandle, cx: &mut TestAppContext) {
        cx.update_window(window, |root, window, cx| {
            window.draw(cx).clear(cx);
            window.draw(cx).clear(cx);
            let root = root.downcast::<InspectorTestRoot>().expect("test root");
            assert_eq!(
                root.read(cx)
                    .child
                    .read(cx)
                    .child_widths
                    .borrow()
                    .as_slice(),
                &[px(10.); 3]
            );
            for frame in [&window.rendered_frame, &window.next_frame] {
                assert_eq!(frame.next_inspector_instance_ids.capacity(), 0);
                assert_eq!(frame.inspector_hitboxes.capacity(), 0);
            }
        })
        .expect("closed inspector has no bookkeeping and no style overrides");
    }
}

/// vue-native fork: `Window::set_assume_active`.
#[cfg(test)]
mod vn_assume_active_tests {
    use crate::{
        Context, FocusHandle, Render, Subscription, TestAppContext, Window, div, prelude::*, px,
        size,
    };
    use std::{cell::Cell, rc::Rc};

    struct Focusable {
        handle: FocusHandle,
        _on_focus: Subscription,
    }

    impl Render for Focusable {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            div().size_full().track_focus(&self.handle)
        }
    }

    #[gpui::test]
    fn an_assumed_active_window_runs_focus_and_ignores_the_os(cx: &mut TestAppContext) {
        let focused = Rc::new(Cell::new(0u32));
        let counter = focused.clone();
        let window = cx.open_window(size(px(200.), px(200.)), move |window, cx| {
            let handle = cx.focus_handle();
            let on_focus = cx.on_focus(&handle, window, move |_, _, _| {
                counter.set(counter.get() + 1)
            });
            Focusable {
                handle,
                _on_focus: on_focus,
            }
        });
        let platform = cx.test_window(window.into());
        platform.simulate_active_status_change(false);
        cx.run_until_parked();

        // An inactive window's focus events carry no path, so nothing hears
        // the focus move.
        window
            .update(cx, |view, window, cx| window.focus(&view.handle, cx))
            .unwrap();
        cx.run_until_parked();
        assert_eq!(focused.get(), 0, "no focus event without activation");

        // Assumed active: the focused element hears it on the next frame.
        window
            .update(cx, |_, window, _| window.set_assume_active(true))
            .unwrap();
        cx.run_until_parked();
        assert_eq!(focused.get(), 1, "the focus event carries the path");
        let active = |cx: &mut TestAppContext| {
            window
                .update(cx, |_, window, _| window.is_window_active())
                .unwrap()
        };
        assert!(active(cx));

        // The OS's activation changes are ignored while it is set.
        platform.simulate_active_status_change(false);
        cx.run_until_parked();
        assert!(active(cx), "still active after the OS says otherwise");

        // Off: back to what the platform reports (a test window: inactive).
        window
            .update(cx, |_, window, _| window.set_assume_active(false))
            .unwrap();
        assert!(!active(cx));
    }
}

/// vue-native fork: rounded content masks, `ContentMask::intersect`'s corner
/// rule, `contains` and `transform_mask`.
/// vue-native fork: outer shadows are cut out of the border box
/// ([`Window::paint_drop_shadows`]), with CSS's spread radii.
#[cfg(test)]
mod vn_shadow_tests {
    use super::{SHADOW_INSET, SHADOW_OUTSIDE_BOX, SHADOW_UNDER_BOX, spread_shadow_radius};
    use crate::{
        BoxShadow, Context, Hsla, TestAppContext, Window, div, point, prelude::*, px, size,
    };

    #[test]
    fn a_spread_grows_a_rounded_corner_and_keeps_a_square_one_square() {
        // A focus ring: rounded-md (6px) and a 3px spread.
        assert_eq!(spread_shadow_radius(px(6.), px(3.)), px(9.));
        assert_eq!(spread_shadow_radius(px(0.), px(3.)), px(0.));
        // Rounded by less than the spread: 1 + (r/s - 1)^3 of the spread.
        assert_eq!(spread_shadow_radius(px(1.5), px(3.)), px(1.5 + 3. * 0.875));
        assert_eq!(spread_shadow_radius(px(6.), px(0.)), px(6.));
        assert_eq!(spread_shadow_radius(px(6.), px(-2.)), px(4.));
        assert_eq!(spread_shadow_radius(px(1.), px(-2.)), px(0.));
    }

    struct Ring {
        under_box: bool,
    }

    impl Render for Ring {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let shadow = |inset: bool| BoxShadow {
                color: Hsla::white().opacity(0.5),
                offset: point(px(0.), px(0.)),
                blur_radius: px(0.),
                spread_radius: px(3.),
                inset,
            };
            let mut d = div()
                .w(px(100.))
                .h(px(36.))
                .rounded_md()
                .shadow(vec![shadow(false), shadow(true)]);
            d.style().vn_shadow_under_box = Some(self.under_box);
            d
        }
    }

    /// The frame's shadows as (kind, top-left radius, element top-left radius), in device px.
    fn paint(under_box: bool, cx: &mut TestAppContext) -> (Vec<(u32, f32, f32)>, f32) {
        let window = cx.open_window(size(px(300.), px(300.)), move |_, _| Ring { under_box });
        cx.run_until_parked();
        window
            .update(cx, |_, window, _| {
                let shadows = window
                    .rendered_frame
                    .scene
                    .shadows
                    .iter()
                    .map(|s| {
                        (
                            s.inset,
                            s.shape_corner_radii.top_left.0,
                            s.corner_radii.top_left.0,
                        )
                    })
                    .collect();
                (shadows, window.scale_factor())
            })
            .unwrap()
    }

    #[gpui::test]
    fn an_outer_shadow_is_cut_out_of_the_border_box_unless_it_stands_in_for_the_box(
        cx: &mut TestAppContext,
    ) {
        let (shadows, scale) = paint(false, cx);
        let outer = shadows
            .iter()
            .find(|s| s.0 != SHADOW_INSET)
            .expect("the outer shadow");
        assert_eq!(
            outer.0, SHADOW_OUTSIDE_BOX,
            "the shaders cut the border box out of it"
        );
        assert_eq!(outer.1, 9. * scale, "6px corner + 3px spread");
        assert_eq!(outer.2, 6. * scale, "the cut-out is the border box itself");
        assert!(
            shadows.iter().any(|s| s.0 == SHADOW_INSET),
            "the inset shadow is unchanged"
        );

        let (shadows, _) = paint(true, cx);
        let outer = shadows
            .iter()
            .find(|s| s.0 != SHADOW_INSET)
            .expect("the outer shadow");
        assert_eq!(outer.0, SHADOW_UNDER_BOX);
    }
}

#[cfg(test)]
mod vn_rounded_mask_tests {
    use super::transform_mask;
    use crate::{Bounds, ContentMask, Corners, TransformationMatrix, point, px, size};

    fn mask(x: f32, y: f32, w: f32, h: f32, radius: f32) -> ContentMask<crate::Pixels> {
        ContentMask {
            bounds: Bounds::new(point(px(x), px(y)), size(px(w), px(h))),
            corner_radii: Corners::all(px(radius)),
            ..Default::default()
        }
    }

    #[test]
    fn rectangles_intersect_exactly_and_stay_square() {
        let a = mask(0., 0., 100., 100., 0.);
        let b = mask(50., 20., 100., 30., 0.);
        let both = a.intersect(&b);
        assert_eq!(
            both.bounds,
            Bounds::new(point(px(50.), px(20.)), size(px(50.), px(30.)))
        );
        assert!(!both.is_rounded());
    }

    #[test]
    fn a_corner_keeps_the_radius_of_the_mask_it_belongs_to() {
        // A rounded card and the square scroller that fills it.
        let card = mask(10., 10., 200., 160., 24.);
        let scroller = mask(10., 10., 200., 160., 0.);
        assert_eq!(
            scroller.intersect(&card).corner_radii,
            Corners::all(px(24.))
        );
        assert_eq!(
            card.intersect(&scroller).corner_radii,
            Corners::all(px(24.))
        );

        // A rect that shares only the card's top edge: its top corners are
        // the card's, its bottom ones are its own.
        let header = mask(10., 10., 200., 60., 0.);
        let clipped = header.intersect(&card);
        assert_eq!(clipped.corner_radii.top_left, px(24.));
        assert_eq!(clipped.corner_radii.top_right, px(24.));
        assert_eq!(clipped.corner_radii.bottom_left, px(0.));
        assert_eq!(clipped.corner_radii.bottom_right, px(0.));

        // Two rounded corners at one point nest; the larger radius is the
        // smaller region.
        let inner = mask(10., 10., 200., 160., 8.);
        assert_eq!(inner.intersect(&card).corner_radii, Corners::all(px(24.)));

        // A rect inside the card's straight span is square, which is exact.
        let row = mask(40., 60., 100., 20., 0.);
        assert!(!row.intersect(&card).is_rounded());

        // The radii still fit the result.
        let sliver = mask(10., 10., 200., 10., 0.);
        let clipped = sliver.intersect(&card);
        assert_eq!(clipped.corner_radii.top_left, px(5.));
    }

    #[test]
    fn contains_follows_the_curve() {
        let avatar = mask(0., 0., 64., 64., 32.);
        assert!(avatar.contains(&point(px(32.), px(32.))));
        assert!(
            avatar.contains(&point(px(32.), px(1.))),
            "the top edge's middle"
        );
        assert!(
            !avatar.contains(&point(px(2.), px(2.))),
            "outside the curve"
        );
        assert!(!avatar.contains(&point(px(62.), px(62.))));
        assert!(
            avatar.contains(&point(px(10.), px(10.))),
            "inside the curve"
        );
        assert!(
            !avatar.contains(&point(px(70.), px(32.))),
            "outside the rect"
        );
        assert!(mask(0., 0., 64., 64., 0.).contains(&point(px(1.), px(1.))));
    }

    #[test]
    fn a_transform_keeps_the_radii_only_while_corners_stay_round() {
        let card = mask(0., 0., 100., 100., 10.);
        let moved = TransformationMatrix {
            rotation_scale: [[1., 0.], [0., 1.]],
            translation: [5., 7.],
        };
        assert_eq!(
            transform_mask(moved, card, 1.).corner_radii,
            Corners::all(px(10.))
        );

        let scaled = TransformationMatrix {
            rotation_scale: [[2., 0.], [0., 3.]],
            translation: [0., 0.],
        };
        assert_eq!(
            transform_mask(scaled, card, 1.).corner_radii,
            Corners::all(px(20.)),
            "the smaller factor"
        );

        let rotated = TransformationMatrix {
            rotation_scale: [[0., 1.], [-1., 0.]],
            translation: [0., 0.],
        };
        assert!(!transform_mask(rotated, card, 1.).is_rounded());
    }
}

/// vue-native fork: `Window::pointer_inside`.
#[cfg(test)]
mod vn_pointer_inside_tests {
    use crate::{
        Context, Modifiers, MouseExitEvent, MouseMoveEvent, PlatformInput, Render, TestAppContext,
        Window, div, point, prelude::*, px, size,
    };
    use std::{cell::Cell, rc::Rc};

    struct Hoverable {
        hovered: Rc<Cell<bool>>,
    }

    impl Render for Hoverable {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let hovered = self.hovered.clone();
            div()
                .id("box")
                .size_full()
                .on_hover(move |is_hovered, _, _| hovered.set(*is_hovered))
        }
    }

    #[gpui::test]
    fn a_pointer_outside_the_window_hovers_nothing(cx: &mut TestAppContext) {
        let hovered = Rc::new(Cell::new(false));
        let state = hovered.clone();
        let window = cx.open_window(size(px(200.), px(200.)), move |_, _| Hoverable {
            hovered: state,
        });
        let mut platform = cx.test_window(window.into());
        let draw = |cx: &mut TestAppContext| {
            window.update(cx, |_, window, _| window.refresh()).unwrap();
            cx.run_until_parked();
        };
        let at = |x: f32, y: f32| point(px(x), px(y));
        let moved = |x: f32, y: f32| {
            PlatformInput::MouseMove(MouseMoveEvent {
                position: at(x, y),
                pressed_button: None,
                modifiers: Modifiers::default(),
            })
        };

        // The test platform reports the cursor at (0, 0), inside the box, as
        // Windows reports wherever the cursor projects. No pointer input has
        // reached the window, so nothing is hovered.
        draw(cx);
        assert!(!hovered.get(), "a cursor that never entered hovers nothing");

        platform.simulate_input(moved(50., 50.));
        draw(cx);
        assert!(hovered.get(), "a move into the box hovers it");

        // The platform says the pointer left (`WM_MOUSELEAVE`). The position
        // is still inside the box, and the next frame's hit test still finds
        // it there.
        platform.simulate_hover_status_change(false);
        draw(cx);
        assert!(!hovered.get(), "a pointer that left hovers nothing");

        platform.simulate_input(moved(60., 60.));
        draw(cx);
        assert!(hovered.get(), "back in");

        platform.simulate_input(PlatformInput::MouseExited(MouseExitEvent {
            position: at(60., 60.),
            pressed_button: None,
            modifiers: Modifiers::default(),
        }));
        draw(cx);
        assert!(!hovered.get(), "MouseExited");
    }

    struct Shaded {
        effect: bool,
        renders: Rc<Cell<usize>>,
    }

    impl Render for Shaded {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            self.renders.set(self.renders.get() + 1);
            let mut element = div().size_full();
            if self.effect {
                let mut spec = crate::EffectSpec::NONE;
                spec.id = 0;
                spec.pointer_param = Some(4);
                element.style().vn_effect = Some(spec);
            }
            element
        }
    }

    #[gpui::test]
    fn only_a_pointer_effect_repaints_when_the_pointer_moves(cx: &mut TestAppContext) {
        let open = |cx: &mut TestAppContext, effect: bool| {
            let renders = Rc::new(Cell::new(0));
            let counted = renders.clone();
            let window = cx.open_window(size(px(200.), px(100.)), move |_, _| Shaded {
                effect,
                renders: counted,
            });
            cx.run_until_parked();
            (window, cx.test_window(window.into()), renders)
        };
        let moved = |x: f32, y: f32| {
            PlatformInput::MouseMove(MouseMoveEvent {
                position: point(px(x), px(y)),
                pressed_button: None,
                modifiers: Modifiers::default(),
            })
        };

        let (_, mut platform, renders) = open(cx, false);
        platform.simulate_input(moved(10., 10.));
        cx.run_until_parked();
        let before = renders.get();
        platform.simulate_input(moved(20., 20.));
        cx.run_until_parked();
        assert_eq!(renders.get(), before, "no pointer effect, no repaint");

        let (shaded, mut platform, renders) = open(cx, true);
        platform.simulate_input(moved(10., 10.));
        cx.run_until_parked();
        let before = renders.get();
        platform.simulate_input(moved(150., 25.));
        cx.run_until_parked();
        assert!(renders.get() > before, "a pointer effect repaints");
        let params = shaded
            .update(cx, |_, window, _| {
                window.rendered_frame.scene.effect_quads[0].params
            })
            .unwrap();
        assert!((params[4] - 0.75).abs() < 1e-4 && (params[5] - 0.25).abs() < 1e-4);
    }

    struct Spinning {
        speed: Rc<Cell<f32>>,
    }

    impl Render for Spinning {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let mut spec = crate::EffectSpec::NONE;
            spec.id = 0;
            spec.animated_param = Some(0);
            spec.params[0] = self.speed.get();
            let mut element = div().id("spinning").size_full();
            element.style().vn_effect = Some(spec);
            element
        }
    }

    #[gpui::test]
    fn a_speed_change_continues_the_phase_instead_of_rescaling_the_clock(cx: &mut TestAppContext) {
        let speed = Rc::new(Cell::new(1.));
        let shared = speed.clone();
        let window = cx.open_window(size(px(200.), px(100.)), move |_, _| Spinning {
            speed: shared,
        });
        cx.run_until_parked();
        let repaint = |cx: &mut TestAppContext| {
            window.update(cx, |_, window, _| window.refresh()).unwrap();
            cx.run_until_parked();
            window
                .update(cx, |_, window, _| {
                    let quad = window.rendered_frame.scene.effect_quads[0];
                    (quad.params[0] * quad.time, quad.time)
                })
                .unwrap()
        };
        // A rescale is only visible once the clock is away from zero.
        std::thread::sleep(std::time::Duration::from_millis(200));
        let (before, then) = repaint(cx);
        assert!(
            (before - then).abs() < 1e-3,
            "an unchanged speed is `speed * time`"
        );

        speed.set(8.);
        let (after, now) = repaint(cx);
        let advanced = after - before;
        assert!(
            advanced >= -1e-3 && advanced <= 8. * (now - then) + 1e-3,
            "the phase moved by {advanced} in {}s",
            now - then
        );
    }
}

#[cfg(test)]
mod vn_tagged_transform_tests {
    use crate::{
        AnyElement, App, Bounds, Context, Element, GlobalElementId, InspectorElementId,
        IntoElement, LayoutId, Pixels, Render, TestAppContext, TransformLength, TransformSpec,
        Window, div, prelude::*, px, size,
    };
    use std::{cell::RefCell, rc::Rc};

    type Seen = Rc<RefCell<Vec<(u32, Bounds<Pixels>, Bounds<Pixels>)>>>;

    /// What an embedder's per-node probe does: tag the subtree, prepaint it,
    /// take the node's transform, and map its layout box through it.
    struct Probe {
        tag: u32,
        inner: AnyElement,
        seen: Seen,
    }

    impl Element for Probe {
        type RequestLayoutState = ();
        type PrepaintState = ();
        fn id(&self) -> Option<crate::ElementId> {
            None
        }
        fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
            None
        }
        fn request_layout(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            window: &mut Window,
            cx: &mut App,
        ) -> (LayoutId, ()) {
            (self.inner.request_layout(window, cx), ())
        }
        fn prepaint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            bounds: Bounds<Pixels>,
            _: &mut (),
            window: &mut Window,
            cx: &mut App,
        ) {
            let ancestors = window.element_transform();
            let (_, own) =
                window.with_hitbox_tag(self.tag, |window| self.inner.prepaint(window, cx));
            let seen = window.transformed_bounds(own.unwrap_or(ancestors), bounds);
            self.seen.borrow_mut().push((self.tag, bounds, seen));
        }
        fn paint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut (),
            _: &mut (),
            window: &mut Window,
            cx: &mut App,
        ) {
            self.inner.paint(window, cx);
        }
    }

    fn moved(x: TransformLength, y: TransformLength, scale: f32) -> TransformSpec {
        TransformSpec {
            translate: (x, y),
            scale: (scale, scale),
            ..TransformSpec::IDENTITY
        }
    }

    /// A popper wrapper laid out at (0, 0) and moved by `translate`, a button
    /// inside it, and a third box scaled inside that.
    struct Popper {
        seen: Seen,
    }

    impl Render for Popper {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let probe = |tag, inner: AnyElement| Probe {
                tag,
                inner,
                seen: self.seen.clone(),
            };
            let mut wrapper = div().w(px(100.)).h(px(80.));
            wrapper.style().vn_transform = Some(moved(
                TransformLength::Pixels(300.),
                TransformLength::Pixels(200.),
                1.0,
            ));
            let mut scaled = div().w(px(20.)).h(px(10.));
            scaled.style().vn_transform =
                Some(moved(TransformLength::ZERO, TransformLength::ZERO, 2.0));
            // Built inside the button under the button's tag, like a
            // `::before` box: its own transform is not the button's.
            let mut pseudo = div().w(px(4.)).h(px(4.));
            pseudo.style().vn_transform = Some(moved(
                TransformLength::Pixels(50.),
                TransformLength::ZERO,
                1.0,
            ));
            let button = div()
                .ml(px(10.))
                .w(px(30.))
                .h(px(20.))
                .child(probe(3, scaled.into_any_element()))
                .child(pseudo);
            div().size_full().child(probe(
                1,
                wrapper
                    .child(probe(2, button.into_any_element()))
                    .into_any_element(),
            ))
        }
    }

    #[gpui::test]
    fn a_probe_sees_its_node_where_the_transforms_put_it(cx: &mut TestAppContext) {
        let seen: Seen = Rc::default();
        let state = seen.clone();
        let window = cx.open_window(size(px(800.), px(600.)), move |_, _| Popper { seen: state });
        window.update(cx, |_, window, _| window.refresh()).unwrap();
        cx.run_until_parked();
        let seen = seen.borrow();
        let at = |tag: u32| *seen.iter().rev().find(|s| s.0 == tag).expect("probed");
        let b = |x: f32, y: f32, w: f32, h: f32| {
            Bounds::new(crate::point(px(x), px(y)), size(px(w), px(h)))
        };
        // Its own translate moves the wrapper; the layout box stays at 0, 0.
        assert_eq!(at(1).1, b(0., 0., 100., 80.));
        assert_eq!(at(1).2, b(300., 200., 100., 80.));
        // A child with no transform of its own moves with its ancestor, and
        // not with the one a box built inside it has.
        assert_eq!(at(2).1, b(10., 0., 30., 20.));
        assert_eq!(at(2).2, b(310., 200., 30., 20.));
        // Its own scale (about its centre) composes with the ancestor's move.
        assert_eq!(at(3).1, b(10., 0., 20., 10.));
        assert_eq!(at(3).2, b(300., 195., 40., 20.));
    }
}
