use crate::{
    AnyElement, AnyEntity, AnyWeakEntity, App, AvailableSpace, Bounds, ContentMask, Context,
    Element, ElementId, Entity, EntityId, GlobalElementId, InspectorElementId, IntoElement,
    LayoutId, PaintIndex, Pixels, Point, PrepaintStateIndex, Render, RenderOnce, Size, Style,
    StyleRefinement, TextStyle, TransformationMatrix, WeakEntity,
};
use crate::{Empty, Window};
use anyhow::Result;
use collections::FxHashSet;
use refineable::Refineable;
use std::mem;
use std::{
    any::{TypeId, type_name},
    fmt,
    ops::Range,
};

/// A dynamically-typed view handle that can be downcast to a specific `Entity<V>`.
///
/// This is the type-erased counterpart to [`ViewElement`]: it holds an entity plus
/// a function pointer to its render, and is itself a [`View`], so embedding it as an
/// element goes through the same [`ViewElement`] machinery as any other view.
#[derive(Clone, Debug)]
pub struct AnyView {
    entity: AnyEntity,
    render: fn(&AnyView, &mut Window, &mut App) -> AnyElement,
    view_type_name: &'static str,
}

impl<V: Render> From<Entity<V>> for AnyView {
    fn from(value: Entity<V>) -> Self {
        AnyView {
            entity: value.into_any(),
            render: any_view::render::<V>,
            view_type_name: type_name::<V>(),
        }
    }
}

impl AnyView {
    /// Embed this view as a cached [`ViewElement`] laid out at `style`.
    ///
    /// The rendered subtree is recycled from the previous frame unless
    /// [Context::notify] was called on the backing entity since it was rendered
    /// (or [Window::refresh] is called, which ignores caching).
    pub fn cached(self, style: StyleRefinement) -> ViewElement<AnyView> {
        self.into_element().cached(style)
    }

    /// Convert this to a weak handle.
    pub fn downgrade(&self) -> AnyWeakView {
        AnyWeakView {
            entity: self.entity.downgrade(),
            render: self.render,
            view_type_name: self.view_type_name,
        }
    }

    /// Convert this to a [Entity] of a specific type.
    /// If this handle does not contain a view of the specified type, returns itself in an `Err` variant.
    pub fn downcast<T: 'static>(self) -> Result<Entity<T>, Self> {
        match self.entity.downcast() {
            Ok(entity) => Ok(entity),
            Err(entity) => Err(Self {
                entity,
                render: self.render,
                view_type_name: self.view_type_name,
            }),
        }
    }

    /// Gets the [TypeId] of the underlying view.
    pub fn entity_type(&self) -> TypeId {
        self.entity.entity_type
    }

    /// The [`EntityId`] of this view.
    pub fn entity_id(&self) -> EntityId {
        self.entity.entity_id()
    }
}

impl PartialEq for AnyView {
    fn eq(&self, other: &Self) -> bool {
        self.entity == other.entity
    }
}

impl Eq for AnyView {}

/// `AnyView` is the type-erased [`View`]: its `render` is a function pointer rather
/// than a concrete type, but it participates in the reactive graph exactly like any
/// other view via [`ViewElement`].
impl View for AnyView {
    fn entity_id(&self) -> Option<EntityId> {
        Some(self.entity.entity_id())
    }

    #[cfg(not(gpui_hot_reload))]
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        (self.render)(&self, window, cx)
    }

    // The stored function pointer was captured from the original binary, so it must be looked up
    // in the jump table to reach the patched render.
    #[cfg(gpui_hot_reload)]
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        subsecond::HotFn::current(self.render).call((&self, window, cx))
    }
}

impl<V: 'static + Render> IntoElement for Entity<V> {
    type Element = ViewElement<Entity<V>>;

    fn into_element(self) -> Self::Element {
        ViewElement::with_type_name(self, type_name::<V>())
    }

    #[inline(never)]
    fn into_any_element(self) -> AnyElement {
        self.into_element().into_any()
    }
}

impl IntoElement for AnyView {
    type Element = ViewElement<AnyView>;

    fn into_element(self) -> Self::Element {
        let view_type_name = self.view_type_name;
        ViewElement::with_type_name(self, view_type_name)
    }
}

/// A weak, dynamically-typed view handle.
pub struct AnyWeakView {
    entity: AnyWeakEntity,
    render: fn(&AnyView, &mut Window, &mut App) -> AnyElement,
    view_type_name: &'static str,
}

impl AnyWeakView {
    /// Upgrade to a strong `AnyView` handle, if the view is still alive.
    pub fn upgrade(&self) -> Option<AnyView> {
        let entity = self.entity.upgrade()?;
        Some(AnyView {
            entity,
            render: self.render,
            view_type_name: self.view_type_name,
        })
    }
}

impl<V: 'static + Render> From<WeakEntity<V>> for AnyWeakView {
    fn from(view: WeakEntity<V>) -> Self {
        AnyWeakView {
            entity: view.into(),
            render: any_view::render::<V>,
            view_type_name: type_name::<V>(),
        }
    }
}

impl PartialEq for AnyWeakView {
    fn eq(&self, other: &Self) -> bool {
        self.entity == other.entity
    }
}

impl std::fmt::Debug for AnyWeakView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnyWeakView")
            .field("entity_id", &self.entity.entity_id)
            .finish_non_exhaustive()
    }
}

mod any_view {
    use crate::{AnyElement, AnyView, App, IntoElement, Render, Window};

    pub(crate) fn render<V: 'static + Render>(
        view: &AnyView,
        window: &mut Window,
        cx: &mut App,
    ) -> AnyElement {
        let view = view.clone().downcast::<V>().unwrap();
        // Record the view's Render type name so the accessibility debug dump can
        // attribute nodes to the view that produced them.
        #[cfg(debug_assertions)]
        window
            .a11y
            .view_type_names
            .insert(view.entity_id(), std::any::type_name::<V>());
        view.update(cx, |view, cx| view.render(window, cx).into_any_element())
    }
}

/// A renderable that participates in GPUI's reactive graph — the unifying model
/// behind [`Render`] and [`RenderOnce`].
///
/// When `entity_id()` returns `Some`, that id becomes the view's identity: it gets
/// a unique element-id space (so internal `use_state` / `.id(..)` never collide
/// across siblings) and `cx.notify()` on that entity re-renders only this view's
/// subtree. `None` behaves like a stateless component.
///
/// You rarely implement `View` directly. `Entity<T: Render>` and any `T: RenderOnce`
/// get a blanket impl below; implement it by hand only when a component needs both
/// parent-supplied props *and* a backing entity for identity.
pub trait View: 'static + Sized {
    /// This view's identity, if it has one. A view typically holds the backing
    /// entity as a field and returns its [`EntityId`] here.
    ///
    /// The id becomes this view's [`ElementId`], so two views keyed on the same
    /// entity must not be rendered at the same position in the element tree
    /// (e.g. as siblings under the same parent): their internal element state
    /// (`use_state`, scroll offsets, etc.) would silently collide. Nesting is
    /// fine — the id is scoped by the parent path.
    fn entity_id(&self) -> Option<EntityId>;

    /// Render this view into an element tree, consuming `self`.
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement;
}

/// A stateless component (`RenderOnce`) is a `View` with no identity.
impl<T: RenderOnce> View for T {
    fn entity_id(&self) -> Option<EntityId> {
        None
    }

    #[inline]
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        RenderOnce::render(self, window, cx)
    }
}

/// An entity that renders itself (`Render`) is a `View` keyed on its own id.
impl<T: Render> View for Entity<T> {
    fn entity_id(&self) -> Option<EntityId> {
        Some(Entity::entity_id(self))
    }

    #[inline]
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        self.update(cx, |this, cx| {
            Render::render(this, window, cx).into_any_element()
        })
    }
}

impl<T: Render> Entity<T> {
    /// Embed this entity as a cached [`ViewElement`] laid out at `style`.
    ///
    /// The rendered subtree is reused until the entity is notified (or the
    /// cached bounds / text style change). Caching requires a definite size:
    /// a cached view is laid out from `style` and is *not* measured from its
    /// contents. Use [`ViewElement::new`] (or `.child(entity)`) for the
    /// uncached case.
    #[track_caller]
    pub fn cached(self, style: StyleRefinement) -> ViewElement<Entity<T>> {
        ViewElement::with_type_name(self, type_name::<T>()).cached(style)
    }
}

/// The element type for [`View`] implementations. Wraps a `View` and hooks it
/// into layout, prepaint, and paint. Constructed via [`ViewElement::new`].
#[doc(hidden)]
pub struct ViewElement<V: View> {
    view: Option<V>,
    entity_id: Option<EntityId>,
    cached_style: Option<StyleRefinement>,
    /// vue-native fork: the node the view is laid out as in its parent's layout.
    layout_id: Option<LayoutId>,
    #[cfg(feature = "profiler")]
    view_type_name: &'static str,
    #[cfg(debug_assertions)]
    source: &'static core::panic::Location<'static>,
}

impl<V: View> ViewElement<V> {
    /// Wrap a [`View`] as an element.
    #[track_caller]
    pub fn new(view: V) -> Self {
        Self::with_type_name(view, type_name::<V>())
    }

    /// Wraps a view whose draw time profiling attributes to `view_type_name`,
    /// such as an entity's type rather than [`Entity`]'s.
    #[track_caller]
    #[cfg_attr(not(feature = "profiler"), expect(unused_variables))]
    pub(crate) fn with_type_name(view: V, view_type_name: &'static str) -> Self {
        let entity_id = view.entity_id();
        ViewElement {
            entity_id,
            cached_style: None,
            layout_id: None,
            #[cfg(feature = "profiler")]
            view_type_name,
            view: Some(view),
            #[cfg(debug_assertions)]
            source: core::panic::Location::caller(),
        }
    }

    /// Enable caching of this view's rendered subtree, laid out at `style`.
    /// The composer supplies the layout style because caching skips rendering
    /// the contents to measure them.
    ///
    /// Crate-private on purpose: caching is only sound for entity-backed views,
    /// where [`Context::notify`] is the contract that busts the cache. A stateless
    /// view has no such contract, so a frozen subtree could never be invalidated.
    /// Reach this through [`Entity::cached`] or [`AnyView::cached`], which are
    /// entity-backed by construction.
    pub(crate) fn cached(mut self, style: StyleRefinement) -> Self {
        self.cached_style = Some(style);
        self
    }
}

struct ViewElementState {
    prepaint_range: Range<PrepaintStateIndex>,
    paint_range: Range<PaintIndex>,
    cache_key: ViewElementCacheKey,
    /// The entities the view accessed while it was last drawn, in any phase,
    /// restored when its prepaint is reused so the window stays subscribed.
    accessed_entities: FxHashSet<EntityId>,
}

struct ViewElementCacheKey {
    bounds: Bounds<Pixels>,
    content_mask: ContentMask<Pixels>,
    text_style: TextStyle,
    /// vue-native fork: the opacity and the CSS `transform` the ancestors
    /// composed. Both are multiplied into every primitive the view paints (and
    /// the transform into its hitboxes), so a replay under a different one
    /// paints the recording's: a subtree cached while its dialog faded in
    /// stayed at the fade's first frames, dim, after the fade had ended. Both
    /// are pushed in prepaint as well as in paint (`Interactivity::prepaint`),
    /// to predict the paint state; hover opacity is corrected after painting.
    opacity: f32,
    transform: TransformationMatrix,
    /// vue-native fork: the `clip-path` shapes around the view, which its
    /// hitboxes carry (`Window::vn_with_clip_shape`).
    vn_clip: Option<std::sync::Arc<crate::VnClipNode>>,
    /// vue-native fork: [`Window::vn_light_limits`], which clipped the colours recorded.
    vn_light: [Option<f32>; 2],
    /// vue-native fork: how far the view's unrounded layout origin lies from its snapped one,
    /// in device pixels, which decides where the edges inside it snap.
    layout_fract: Point<f32>,
    /// vue-native fork: the view's unrounded layout size, the space its subtree is laid out in.
    layout_size: Size<Pixels>,
}

#[cfg(not(gpui_hot_reload))]
#[inline]
fn render_view<V: View>(view: V, window: &mut Window, cx: &mut App) -> AnyElement {
    view.render(window, cx).into_any_element()
}

/// Every view and component render passes through this hot-patchable boundary, so the
/// patched code for that render and everything it calls runs on the next frame.
#[cfg(gpui_hot_reload)]
fn render_view<V: View>(view: V, window: &mut Window, cx: &mut App) -> AnyElement {
    #[inline(never)]
    fn render_view_impl<V: View>(view: V, window: &mut Window, cx: &mut App) -> AnyElement {
        view.render(window, cx).into_any_element()
    }

    subsecond::HotFn::current(render_view_impl::<V>).call((view, window, cx))
}

impl<V: View> Element for ViewElement<V> {
    type RequestLayoutState = Option<AnyElement>;
    type PrepaintState = Option<AnyElement>;

    fn id(&self) -> Option<ElementId> {
        self.entity_id.map(ElementId::View)
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        #[cfg(debug_assertions)]
        return Some(self.source);

        #[cfg(not(debug_assertions))]
        return None;
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        if let Some(entity_id) = self.entity_id {
            // Stateful path: create a reactive boundary.
            #[cfg(feature = "profiler")]
            let start = window.window_profiler.begin_view();
            let view = &mut self.view;
            let layout = request_layout_view(
                entity_id,
                self.cached_style.as_ref(),
                window,
                cx,
                &mut |window, cx| render_view(view.take().unwrap(), window, cx),
            );
            self.layout_id = Some(layout.0);
            #[cfg(feature = "profiler")]
            window.window_profiler.end_view(
                start,
                self.view_type_name,
                crate::profiler::ViewPhase::RequestLayout,
            );
            layout
        } else {
            // Stateless path: isolate subtree via type name (no entity identity).
            request_layout_component(type_name::<V>(), window, cx, &mut |window, cx| {
                render_view(self.view.take().unwrap(), window, cx)
            })
        }
    }

    fn prepaint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        element: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<AnyElement> {
        if let Some(entity_id) = self.entity_id {
            // Stateful path.
            #[cfg(feature = "profiler")]
            let start = window.window_profiler.begin_view();
            let prepainted = prepaint_view(
                entity_id,
                global_id,
                bounds,
                self.layout_id,
                element,
                window,
                cx,
                &mut |window, cx| render_view(self.view.take().unwrap(), window, cx),
            );
            #[cfg(feature = "profiler")]
            window.window_profiler.end_view(
                start,
                self.view_type_name,
                crate::profiler::ViewPhase::Prepaint,
            );
            prepainted
        } else {
            // Stateless path: just prepaint the element.
            prepaint_component(type_name::<V>(), element, window, cx)
        }
    }

    fn paint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        element: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        if let Some(entity_id) = self.entity_id {
            // Stateful path.
            #[cfg(feature = "profiler")]
            let start = window.window_profiler.begin_view();
            paint_view(
                entity_id,
                self.cached_style.is_some(),
                global_id,
                element,
                window,
                cx,
            );
            #[cfg(feature = "profiler")]
            window.window_profiler.end_view(
                start,
                self.view_type_name,
                crate::profiler::ViewPhase::Paint,
            );
        } else {
            // Stateless path: just paint the element.
            paint_component(std::any::type_name::<V>(), element, window, cx);
        }
    }
}

/// A view that renders nothing
pub struct EmptyView;

impl Render for EmptyView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        Empty
    }
}

#[inline(never)]
fn request_layout_view(
    entity_id: EntityId,
    cached_style: Option<&StyleRefinement>,
    window: &mut Window,
    cx: &mut App,
    render: &mut dyn FnMut(&mut Window, &mut App) -> AnyElement,
) -> (LayoutId, Option<AnyElement>) {
    window.with_rendered_view(entity_id, |window| {
        let caching_disabled = window.is_inspector_picking(cx);
        match cached_style {
            Some(style) if !caching_disabled => {
                let mut root_style = Style::default();
                root_style.refine(style);
                let layout_id = window.request_layout(root_style, None, cx);
                (layout_id, None)
            }
            _ => {
                let mut element = render(window, cx);
                let layout_id = element.request_layout(window, cx);
                (layout_id, Some(element))
            }
        }
    })
}

#[inline(never)]
fn request_layout_component(
    name: &'static str,
    window: &mut Window,
    cx: &mut App,
    render: &mut dyn FnMut(&mut Window, &mut App) -> AnyElement,
) -> (LayoutId, Option<AnyElement>) {
    window.with_id(ElementId::from(name), |window| {
        let mut element = render(window, cx);
        let layout_id = element.request_layout(window, cx);
        (layout_id, Some(element))
    })
}

#[inline(never)]
fn prepaint_view(
    entity_id: EntityId,
    global_id: Option<&GlobalElementId>,
    bounds: Bounds<Pixels>,
    layout_id: Option<LayoutId>,
    element: &mut Option<AnyElement>,
    window: &mut Window,
    cx: &mut App,
    render: &mut dyn FnMut(&mut Window, &mut App) -> AnyElement,
) -> Option<AnyElement> {
    window.set_view_id(entity_id);
    window.with_rendered_view(entity_id, |window| {
        if let Some(mut element) = element.take() {
            element.prepaint(window, cx);
            return Some(element);
        }

        let layout_origin = layout_id.and_then(|id| window.vn_unrounded_layout_origin(id));
        let layout_fract = layout_origin
            .map(|origin| origin - origin.map(crate::util::round_half_toward_zero))
            .unwrap_or_default();
        let layout_size = layout_id
            .and_then(|id| window.vn_unrounded_layout_size(id))
            .unwrap_or(bounds.size);

        window.with_element_state::<ViewElementState, _>(
            global_id.unwrap(),
            |element_state, window| {
                let content_mask = window.content_mask();
                let text_style = window.text_style();
                let opacity = window.element_opacity();
                let transform = window.element_transform();
                let vn_clip = window.vn_clip_stack.clone();
                let vn_light = window.vn_light_limits();

                // Opacity is compared by bits so that a NaN opacity still matches itself
                // and the view keeps using its cache.
                if let Some(mut element_state) = element_state
                    && element_state.cache_key.bounds == bounds
                    && element_state.cache_key.content_mask == content_mask
                    && element_state.cache_key.text_style == text_style
                    && element_state.cache_key.opacity.to_bits() == opacity.to_bits()
                    && element_state.cache_key.transform == transform
                    && crate::VnClipNode::same(&element_state.cache_key.vn_clip, &vn_clip)
                    && element_state
                        .cache_key
                        .vn_light
                        .map(|l| l.map(f32::to_bits))
                        == vn_light.map(|l| l.map(f32::to_bits))
                    && element_state.cache_key.layout_fract.map(f32::to_bits)
                        == layout_fract.map(f32::to_bits)
                    && element_state.cache_key.layout_size.map(|v| v.0.to_bits())
                        == layout_size.map(|v| v.0.to_bits())
                    && !window.dirty_views.contains(&entity_id)
                    && !window.refreshing
                {
                    let prepaint_start = window.prepaint_index();
                    window.reuse_prepaint(element_state.prepaint_range.clone());
                    cx.entities
                        .extend_accessed(element_state.accessed_entities.iter().copied());
                    let prepaint_end = window.prepaint_index();
                    element_state.prepaint_range = prepaint_start..prepaint_end;

                    return (None, element_state);
                }

                let refreshing = mem::replace(&mut window.refreshing, true);
                let prepaint_start = window.prepaint_index();
                let (element, accessed_entities) = cx.detect_accessed_entities(|cx| {
                    let mut element = render(window, cx);
                    // Laid out on its own, the subtree would snap its edges relative to the
                    // view's snapped origin and land a device pixel away from where the
                    // frames that lay it out inline put it.
                    let root = element.request_layout(window, cx);
                    if let Some(origin) = layout_origin {
                        window.vn_set_layout_root_origin(root, origin);
                    }
                    element.layout_as_root(Size::<AvailableSpace>::from(layout_size), window, cx);
                    element.prepaint_at(bounds.origin, window, cx);
                    element
                });

                let prepaint_end = window.prepaint_index();
                window.refreshing = refreshing;

                (
                    Some(element),
                    ViewElementState {
                        accessed_entities,
                        prepaint_range: prepaint_start..prepaint_end,
                        paint_range: PaintIndex::default()..PaintIndex::default(),
                        cache_key: ViewElementCacheKey {
                            bounds,
                            content_mask,
                            text_style,
                            opacity,
                            transform,
                            vn_clip,
                            vn_light,
                            layout_fract,
                            layout_size,
                        },
                    },
                )
            },
        )
    })
}

#[inline(never)]
fn prepaint_component(
    name: &'static str,
    element: &mut Option<AnyElement>,
    window: &mut Window,
    cx: &mut App,
) -> Option<AnyElement> {
    window.with_id(ElementId::from(name), |window| {
        element.as_mut().unwrap().prepaint(window, cx);
    });
    Some(element.take().unwrap())
}

#[inline(never)]
fn paint_view(
    entity_id: EntityId,
    cached: bool,
    global_id: Option<&GlobalElementId>,
    element: &mut Option<AnyElement>,
    window: &mut Window,
    cx: &mut App,
) {
    window.with_rendered_view(entity_id, |window| {
        let caching_disabled = window.is_inspector_picking(cx);
        if cached && !caching_disabled {
            window.with_element_state::<ViewElementState, _>(
                global_id.unwrap(),
                |element_state, window| {
                    let mut element_state = element_state.unwrap();

                    let paint_start = window.paint_index();
                    let opacity = window.element_opacity();
                    let vn_light = window.vn_light_limits();

                    // Prepaint can only predict the opacity paint applies: an ancestor's
                    // hover or drag-over style depends on this frame's hit test, which
                    // isn't known until prepaint finishes. The key records what was
                    // actually painted, and output replayed under a different opacity is
                    // redrawn on the next frame. vue-native fork: the light limits too.
                    if let Some(element) = element {
                        let refreshing = mem::replace(&mut window.refreshing, true);
                        let ((), accessed_entities) =
                            cx.detect_accessed_entities(|cx| element.paint(window, cx));
                        element_state.accessed_entities.extend(accessed_entities);
                        window.refreshing = refreshing;
                        element_state.cache_key.opacity = opacity;
                        element_state.cache_key.vn_light = vn_light;
                    } else {
                        window.reuse_paint(element_state.paint_range.clone());
                        let light_bits = |l: [Option<f32>; 2]| l.map(|l| l.map(f32::to_bits));
                        if element_state.cache_key.opacity.to_bits() != opacity.to_bits()
                            || light_bits(element_state.cache_key.vn_light) != light_bits(vn_light)
                        {
                            window.request_animation_frame();
                        }
                    }

                    let paint_end = window.paint_index();
                    element_state.paint_range = paint_start..paint_end;

                    ((), element_state)
                },
            )
        } else {
            element.as_mut().unwrap().paint(window, cx);
        }
    });
}

#[inline(never)]
fn paint_component(
    name: &'static str,
    element: &mut Option<AnyElement>,
    window: &mut Window,
    cx: &mut App,
) {
    window.with_id(ElementId::Name(name.into()), |window| {
        element.as_mut().unwrap().paint(window, cx);
    });
}

/// vue-native fork: [`ViewElementCacheKey`]'s opacity and transform.
#[cfg(test)]
mod vn_cache_key_tests {
    use crate::{
        AnyWindowHandle, Context, Entity, Render, StyleRefinement, TestAppContext, TransformSpec,
        Window, div, prelude::*, px, size,
    };
    use std::{cell::Cell, rc::Rc};

    struct CaptionRoot {
        child: Entity<CaptionChild>,
        uncached_drag_parent: bool,
    }
    struct CaptionChild {
        renders: Rc<Cell<u32>>,
        own_drag_region: bool,
    }
    impl Render for CaptionRoot {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .size_full()
                .when(self.uncached_drag_parent, |element| {
                    element.window_control_area(crate::WindowControlArea::Drag)
                })
                .child(
                    self.child
                        .clone()
                        .cached(StyleRefinement::default().w(px(200.)).h(px(40.))),
                )
        }
    }
    impl Render for CaptionChild {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders.set(self.renders.get() + 1);
            div()
                .size_full()
                .when(self.own_drag_region, |element| {
                    element.window_control_area(crate::WindowControlArea::Drag)
                })
                .child(
                    div()
                        .w(px(50.))
                        .h(px(40.))
                        .window_control_area(crate::WindowControlArea::NoDrag),
                )
        }
    }
    fn caption_frame(handle: AnyWindowHandle, cx: &mut TestAppContext) {
        cx.update_window(handle, |root, window, cx| {
            root.downcast::<CaptionRoot>()
                .expect("caption root")
                .update(cx, |_, cx| cx.notify());
            window.draw(cx).clear(cx);
            assert_eq!(
                window.window_control_area_at(crate::point(px(100.), px(20.))),
                Some(crate::WindowControlArea::Drag)
            );
            assert_eq!(
                window.window_control_area_at(crate::point(px(25.), px(20.))),
                Some(crate::WindowControlArea::NoDrag)
            );
        })
        .expect("draw caption");
    }
    #[gpui::test]
    fn cached_caption_replays_drag_and_no_drag_regions(cx: &mut TestAppContext) {
        let renders = Rc::new(Cell::new(0));
        let counter = renders.clone();
        let handle = cx
            .open_window(size(px(240.), px(100.)), move |_, cx| CaptionRoot {
                child: cx.new(|_| CaptionChild {
                    renders: counter,
                    own_drag_region: true,
                }),
                uncached_drag_parent: false,
            })
            .into();
        caption_frame(handle, cx);
        let first = renders.get();
        for _ in 0..20 {
            caption_frame(handle, cx);
        }
        assert_eq!(
            renders.get(),
            first,
            "caption must replay rather than being rebuilt to keep dragging"
        );
    }
    #[gpui::test]
    fn cached_no_drag_cutout_does_not_become_its_uncached_drag_parent(cx: &mut TestAppContext) {
        let renders = Rc::new(Cell::new(0));
        let counter = renders.clone();
        let handle = cx
            .open_window(size(px(240.), px(100.)), move |_, cx| CaptionRoot {
                child: cx.new(|_| CaptionChild {
                    renders: counter,
                    own_drag_region: false,
                }),
                uncached_drag_parent: true,
            })
            .into();
        caption_frame(handle, cx);
        let first = renders.get();
        for _ in 0..20 {
            caption_frame(handle, cx);
        }
        assert_eq!(renders.get(), first);
    }
    #[gpui::test]
    fn caption_hit_test_uses_requested_point_without_a_preceding_move(cx: &mut TestAppContext) {
        let handle = cx.open_window(size(px(240.), px(100.)), move |_, cx| CaptionRoot {
            child: cx.new(|_| CaptionChild {
                renders: Rc::new(Cell::new(0)),
                own_drag_region: true,
            }),
            uncached_drag_parent: false,
        });
        caption_frame(handle.into(), cx);
        handle
            .update(cx, |_, window, cx| {
                window.dispatch_event(
                    crate::PlatformInput::MouseMove(crate::MouseMoveEvent {
                        position: crate::point(px(25.), px(20.)),
                        pressed_button: None,
                        modifiers: Default::default(),
                    }),
                    cx,
                );
                assert_eq!(
                    window.window_control_area_at(crate::point(px(100.), px(20.))),
                    Some(crate::WindowControlArea::Drag)
                );
                assert_eq!(
                    window.window_control_area_at(crate::point(px(25.), px(20.))),
                    Some(crate::WindowControlArea::NoDrag)
                );
            })
            .expect("hit test without another mouse move");
    }

    struct Root {
        child: Entity<Child>,
        opacity: f32,
        scale: f32,
    }

    impl Render for Root {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let mut outer = div().size_full().opacity(self.opacity);
            outer.style().vn_transform = Some(TransformSpec {
                scale: (self.scale, self.scale),
                ..TransformSpec::IDENTITY
            });
            outer.child(
                self.child
                    .clone()
                    .cached(StyleRefinement::default().size(px(50.))),
            )
        }
    }

    struct Child {
        renders: Rc<Cell<u32>>,
    }

    impl Render for Child {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            self.renders.set(self.renders.get() + 1);
            div().size_full().bg(crate::red())
        }
    }

    /// Sets the root's opacity and scale, rebuilds it, and draws.
    fn frame(window: AnyWindowHandle, cx: &mut TestAppContext, opacity: f32, scale: f32) {
        cx.update_window(window, |root, window, cx| {
            let root = root.downcast::<Root>().expect("test root");
            root.update(cx, |root, cx| {
                root.opacity = opacity;
                root.scale = scale;
                cx.notify();
            });
            window.draw(cx).clear(cx);
        })
        .expect("draw");
    }

    #[gpui::test]
    fn a_cached_view_renders_again_under_a_new_opacity_or_transform(cx: &mut TestAppContext) {
        let renders = Rc::new(Cell::new(0u32));
        let counter = renders.clone();
        let window = cx.open_window(size(px(200.), px(200.)), move |_, cx| Root {
            child: cx.new(|_| Child { renders: counter }),
            opacity: 0.1,
            scale: 1.0,
        });
        let window: AnyWindowHandle = window.into();
        frame(window, cx, 0.1, 1.0);
        let first = renders.get();
        assert!(first >= 1, "the first frame renders the child");

        // Nothing it composes changed: the recording replays.
        frame(window, cx, 0.1, 1.0);
        assert_eq!(renders.get(), first, "same opacity and transform: replayed");

        // The parent fades in: the recording holds 0.1 in every primitive.
        frame(window, cx, 0.6, 1.0);
        assert_eq!(renders.get(), first + 1, "a new opacity renders");
        frame(window, cx, 1.0, 1.0);
        assert_eq!(renders.get(), first + 2, "and the next one");
        frame(window, cx, 1.0, 1.0);
        assert_eq!(renders.get(), first + 2, "the fade over: replayed again");

        // The parent zooms: its matrix is in every primitive and hitbox.
        frame(window, cx, 1.0, 0.95);
        assert_eq!(renders.get(), first + 3, "a new transform renders");
        frame(window, cx, 1.0, 0.95);
        assert_eq!(renders.get(), first + 3, "the same transform replays");
    }
}
