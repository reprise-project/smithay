use std::{cell::Cell, collections::VecDeque, convert::Infallible, sync::Arc};

use crate::{
    backend::{
        allocator::Fourcc,
        renderer::{
            Color32F, ContextId, DebugFlags, Frame, Renderer, RendererSuper, Texture, TextureFilter,
            element::{Element, Id, RenderElement},
            sync::SyncPoint,
            utils::{CommitCounter, DamageSet, OpaqueRegions},
        },
    },
    utils::{Buffer, Physical, Point, Rectangle, Scale, Size, Transform, user_data::UserDataMap},
};

use super::OutputDamageTracker;

type Rect = Rectangle<i32, Physical>;

const OUTPUT: (i32, i32) = (72, 54);

fn rect(x: i32, y: i32, w: i32, h: i32) -> Rect {
    Rectangle::new((x, y).into(), (w, h).into())
}

/// A pixel drawn over another. It depends on both and on their order, so no change can hide.
fn over(below: u64, above: u64) -> u64 {
    let x = (below.rotate_left(23) ^ above).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^ (x >> 29)
}

/// Draws into a plain array of pixels.
#[derive(Debug)]
struct SoftRenderer;

#[derive(Debug, Clone)]
struct SoftBuffer(Vec<u64>);

#[derive(Debug)]
struct SoftFrame<'a>(&'a mut SoftBuffer);

#[derive(Debug)]
struct NoTexture;

impl SoftBuffer {
    fn filled(pixel: u64) -> Self {
        Self(vec![pixel; (OUTPUT.0 * OUTPUT.1) as usize])
    }

    fn at(&mut self, x: i32, y: i32) -> &mut u64 {
        &mut self.0[(y * OUTPUT.0 + x) as usize]
    }
}

impl Texture for SoftBuffer {
    fn width(&self) -> u32 {
        OUTPUT.0 as u32
    }
    fn height(&self) -> u32 {
        OUTPUT.1 as u32
    }
    fn format(&self) -> Option<Fourcc> {
        None
    }
}

impl Texture for NoTexture {
    fn width(&self) -> u32 {
        0
    }
    fn height(&self) -> u32 {
        0
    }
    fn format(&self) -> Option<Fourcc> {
        None
    }
}

impl RendererSuper for SoftRenderer {
    type Error = Infallible;
    type TextureId = NoTexture;
    type Framebuffer<'buffer> = SoftBuffer;
    type Frame<'frame, 'buffer>
        = SoftFrame<'frame>
    where
        'buffer: 'frame,
        Self: 'frame;
}

impl Renderer for SoftRenderer {
    fn context_id(&self) -> ContextId<NoTexture> {
        ContextId::new()
    }
    fn downscale_filter(&mut self, _: TextureFilter) -> Result<(), Infallible> {
        Ok(())
    }
    fn upscale_filter(&mut self, _: TextureFilter) -> Result<(), Infallible> {
        Ok(())
    }
    fn set_debug_flags(&mut self, _: DebugFlags) {}
    fn debug_flags(&self) -> DebugFlags {
        DebugFlags::empty()
    }
    fn render<'frame, 'buffer>(
        &'frame mut self,
        framebuffer: &'frame mut SoftBuffer,
        _: Size<i32, Physical>,
        _: Transform,
    ) -> Result<SoftFrame<'frame>, Infallible>
    where
        'buffer: 'frame,
    {
        Ok(SoftFrame(framebuffer))
    }
    fn wait(&mut self, _: &SyncPoint) -> Result<(), Infallible> {
        Ok(())
    }
}

const CLEARED: u64 = 7;

impl Frame for SoftFrame<'_> {
    type Error = Infallible;
    type TextureId = NoTexture;

    fn context_id(&self) -> ContextId<NoTexture> {
        ContextId::new()
    }
    fn clear(&mut self, _: Color32F, at: &[Rect]) -> Result<(), Infallible> {
        for (x, y) in at.iter().flat_map(points) {
            *self.0.at(x, y) = CLEARED;
        }
        Ok(())
    }
    fn draw_solid(&mut self, _: Rect, _: &[Rect], _: Color32F) -> Result<(), Infallible> {
        unreachable!()
    }
    fn render_texture_from_to(
        &mut self,
        _: &NoTexture,
        _: Rectangle<f64, Buffer>,
        _: Rect,
        _: &[Rect],
        _: &[Rect],
        _: Transform,
        _: f32,
    ) -> Result<(), Infallible> {
        unreachable!()
    }
    fn transformation(&self) -> Transform {
        Transform::Normal
    }
    fn output_size(&self) -> Size<i32, Physical> {
        OUTPUT.into()
    }
    fn wait(&mut self, _: &SyncPoint) -> Result<(), Infallible> {
        Ok(())
    }
    fn finish(self) -> Result<SyncPoint, Infallible> {
        Ok(SyncPoint::signaled())
    }
}

fn points(r: &Rect) -> impl Iterator<Item = (i32, i32)> + use<> {
    let r = *r;
    (r.loc.y..r.loc.y + r.size.h).flat_map(move |y| (r.loc.x..r.loc.x + r.size.w).map(move |x| (x, y)))
}

/// What a client or the compositor shows, in one place or more.
#[derive(Debug, Clone)]
struct Source {
    id: Id,
    size: Size<i32, Physical>,
    pixels: Arc<Vec<u64>>,
    commit: CommitCounter,
    /// What each commit since the last resize changed.
    damage: Vec<Rect>,
    /// Where the pixels are opaque.
    solid: Rect,
    /// The part of `solid` it tells the renderer about.
    told: Option<Rect>,
    effect: bool,
}

impl Source {
    fn new(size: impl Into<Size<i32, Physical>>) -> Self {
        let size = size.into();
        Self {
            id: Id::new(),
            size,
            pixels: Arc::new(vec![1; (size.w * size.h) as usize]),
            commit: CommitCounter::default(),
            damage: Vec::new(),
            solid: Rectangle::default(),
            told: None,
            effect: false,
        }
    }

    fn opaque(size: impl Into<Size<i32, Physical>>) -> Self {
        let mut source = Self::new(size);
        source.solid = Rectangle::from_size(source.size);
        source.told = Some(source.solid);
        source
    }

    fn effect(size: impl Into<Size<i32, Physical>>) -> Self {
        let mut source = Self::new(size);
        source.effect = true;
        source
    }

    fn draw(&mut self, at: Rect, pixel: u64) {
        let w = self.size.w;
        let pixels = Arc::make_mut(&mut self.pixels);
        for (x, y) in points(&at) {
            pixels[(y * w + x) as usize] = pixel;
        }
        self.damage.push(at);
        self.commit.increment();
    }

    fn at(&self, x: i32, y: i32) -> Shown {
        Shown {
            source: self.clone(),
            loc: (x, y).into(),
            alpha: 1.0,
        }
    }
}

#[derive(Debug, Clone)]
struct Shown {
    source: Source,
    loc: Point<i32, Physical>,
    alpha: f32,
}

impl Shown {
    fn pixel(&self, below: u64, at: Point<i32, Physical>, captured: u64) -> u64 {
        let pixel = self.source.pixels[(at.y * self.source.size.w + at.x) as usize];
        if self.alpha == 1.0 && self.source.solid.contains(at) {
            return pixel;
        }
        over(over(below, pixel), over(captured, self.alpha.to_bits() as u64))
    }
}

impl Element for Shown {
    fn id(&self) -> &Id {
        &self.source.id
    }
    fn current_commit(&self) -> CommitCounter {
        self.source.commit
    }
    fn src(&self) -> Rectangle<f64, Buffer> {
        Rectangle::from_size((self.source.size.w as f64, self.source.size.h as f64).into())
    }
    fn geometry(&self, _: Scale<f64>) -> Rect {
        Rectangle::new(self.loc, self.source.size)
    }
    fn damage_since(&self, _: Scale<f64>, commit: Option<CommitCounter>) -> DamageSet<i32, Physical> {
        let damage = &self.source.damage;
        match self.source.commit.distance(commit) {
            Some(commits) if commits <= damage.len() => {
                DamageSet::from_slice(&damage[damage.len() - commits..])
            }
            _ => DamageSet::from_slice(&[Rectangle::from_size(self.source.size)]),
        }
    }
    fn opaque_regions(&self, _: Scale<f64>) -> OpaqueRegions<i32, Physical> {
        match self.source.told {
            Some(told) if self.alpha == 1.0 => OpaqueRegions::from_slice(&[told]),
            _ => OpaqueRegions::default(),
        }
    }
    fn alpha(&self) -> f32 {
        self.alpha
    }
    fn is_framebuffer_effect(&self) -> bool {
        self.source.effect
    }
}

impl RenderElement<SoftRenderer> for Shown {
    fn draw(
        &self,
        frame: &mut SoftFrame<'_>,
        _: Rectangle<f64, Buffer>,
        dst: Rect,
        damage: &[Rect],
        _: &[Rect],
        cache: Option<&UserDataMap>,
    ) -> Result<(), Infallible> {
        let captured = cache.and_then(|c| c.get::<Cell<u64>>()).map_or(0, Cell::get);
        assert!(!self.source.effect || captured != 0, "drawn before a capture");
        for (x, y) in damage.iter().flat_map(points) {
            let pixel = frame.0.at(dst.loc.x + x, dst.loc.y + y);
            *pixel = self.pixel(*pixel, (x, y).into(), captured);
        }
        Ok(())
    }

    fn capture_framebuffer(
        &self,
        frame: &mut SoftFrame<'_>,
        _: Rectangle<f64, Buffer>,
        dst: Rect,
        cache: &UserDataMap,
    ) -> Result<(), Infallible> {
        let read = dst.intersection(Rectangle::from_size(OUTPUT.into())).unwrap();
        let captured = points(&read).fold(1, |acc, (x, y)| over(acc, *frame.0.at(x, y)));
        cache.insert_if_missing(|| Cell::new(0u64));
        cache.get::<Cell<u64>>().unwrap().set(captured);
        Ok(())
    }
}

fn tracker() -> OutputDamageTracker {
    OutputDamageTracker::new(OUTPUT, 1.0, Transform::Normal)
}

/// Draw `elements` over `buffer`, of that age. `None` when nothing needed drawing.
fn render(
    tracker: &mut OutputDamageTracker,
    mut buffer: SoftBuffer,
    age: usize,
    elements: &[Shown],
) -> Option<SoftBuffer> {
    let clear = [0.0, 0.0, 0.0, 1.0];
    (tracker.render_output(&mut SoftRenderer, &mut buffer, age, elements, clear))
        .unwrap()
        .damage
        .is_some()
        .then_some(buffer)
}

/// Draw `elements` whole, back to front, without a tracker. Knows no framebuffer effects.
fn painted(elements: &[Shown]) -> SoftBuffer {
    let mut buffer = SoftBuffer::filled(CLEARED);
    for e in elements.iter().rev() {
        let geometry = e.geometry(1.0.into());
        for (x, y) in (geometry.intersection(Rectangle::from_size(OUTPUT.into())).iter()).flat_map(points) {
            let pixel = buffer.at(x, y);
            *pixel = e.pixel(*pixel, Point::from((x, y)) - geometry.loc, 0);
        }
    }
    buffer
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let x = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn between(&mut self, from: i32, to: i32) -> i32 {
        from + self.below((to - from) as usize) as i32
    }
    fn part(&mut self, of: Size<i32, Physical>) -> Rect {
        let (x, y) = (self.between(0, of.w), self.between(0, of.h));
        rect(x, y, self.between(1, of.w - x + 1), self.between(1, of.h - y + 1))
    }
}

const SEEDS: u64 = 150;

/// A stack of elements, front to back, by source, place and alpha.
struct Scene {
    sources: Vec<Source>,
    stack: Vec<(usize, Point<i32, Physical>, f32)>,
    effects: bool,
}

impl Scene {
    fn source(&mut self, rng: &mut Rng) -> usize {
        // One gone may come back, or show in a second place.
        if self.sources.len() > 8 || (!self.sources.is_empty() && rng.below(3) == 0) {
            return rng.below(self.sources.len());
        }
        let size = match rng.below(6) {
            0 => OUTPUT.into(),
            _ => (rng.between(4, 48), rng.between(4, 40)).into(),
        };
        let mut source = match rng.below(4) {
            0 if self.effects => Source::effect(size),
            1 => Source::new(size),
            _ => Source::opaque(size),
        };
        if !source.effect && rng.below(3) == 0 {
            source.solid = rng.part(size);
            source.told = Some(source.solid);
        }
        source.draw(Rectangle::from_size(size), rng.next());
        self.sources.push(source);
        self.sources.len() - 1
    }

    fn change(&mut self, rng: &mut Rng) {
        let place = |rng: &mut Rng| Point::from((rng.between(-20, OUTPUT.0), rng.between(-20, OUTPUT.1)));
        if self.stack.len() < 2 || (self.stack.len() < 9 && rng.below(4) == 0) {
            let at = rng.below(self.stack.len() + 1);
            let source = self.source(rng);
            let loc = place(rng);
            self.stack.insert(at, (source, loc, 1.0));
            return;
        }
        let i = rng.below(self.stack.len());
        let source = &mut self.sources[self.stack[i].0];
        match rng.below(10) {
            0 | 1 => {
                self.stack.remove(i);
            }
            2 => {
                let moved = self.stack.remove(i);
                self.stack.insert(0, moved);
            }
            3 => {
                let moved = self.stack.remove(i);
                self.stack.insert(rng.below(self.stack.len() + 1), moved);
            }
            4 => self.stack[i].1 = place(rng),
            5 => self.stack[i].2 = [1.0, 0.5][rng.below(2)],
            6 => source.told = [None, Some(source.solid)][rng.below(2)],
            7 => {
                source.size = (rng.between(4, 48), rng.between(4, 40)).into();
                source.pixels = Arc::new(vec![rng.next(); (source.size.w * source.size.h) as usize]);
                source.solid = [Rectangle::default(), Rectangle::from_size(source.size)]
                    [usize::from(!source.effect && rng.below(2) == 0)];
                source.told = Some(source.solid).filter(|s| !s.is_empty());
                source.damage.clear();
                source.commit.increment();
            }
            _ => {
                let part = rng.part(source.size);
                source.draw(part, rng.next());
            }
        }
    }

    fn elements(&self) -> Vec<Shown> {
        let shown = |&(source, loc, alpha): &(usize, Point<i32, Physical>, f32)| Shown {
            source: self.sources[source].clone(),
            loc,
            alpha,
        };
        self.stack.iter().map(shown).collect()
    }
}

#[test]
fn drawing_only_the_damage_gives_the_pixels_of_a_full_repaint() {
    for seed in 0..SEEDS {
        let mut rng = Rng(seed);
        let mut scene = Scene {
            sources: Vec::new(),
            stack: Vec::new(),
            effects: seed % 2 == 0,
        };
        let mut tracker = tracker();
        let mut shown: VecDeque<SoftBuffer> = VecDeque::new();
        for frame in 0..60 {
            for _ in 0..rng.below(4) {
                scene.change(&mut rng);
            }
            let elements = scene.elements();
            let age = match rng.below(12) {
                0 => 0,
                n => (n % 3 + 1).min(shown.len()),
            };
            let buffer = match age {
                0 => SoftBuffer::filled(rng.next()),
                age => shown[age - 1].clone(),
            };
            if let Some(drawn) = render(&mut tracker, buffer, age, &elements) {
                shown.push_front(drawn);
                shown.truncate(3);
            }
            let whole = render(&mut self::tracker(), SoftBuffer::filled(0), 0, &elements).unwrap();
            assert!(
                shown[0].0 == whole.0,
                "seed {seed}, frame {frame}, a buffer of age {age}"
            );
            if !elements.iter().any(|e| e.is_framebuffer_effect()) {
                assert!(
                    whole.0 == painted(&elements).0,
                    "seed {seed}, frame {frame}, whole"
                );
            }
        }
    }
}

/// The damage `next` causes after `last`.
fn damage(last: &[Shown], next: &[Shown]) -> Vec<Rect> {
    let mut tracker = tracker();
    tracker.damage_output(1, last).unwrap();
    let (damage, _) = tracker.damage_output(1, next).unwrap();
    let mut damage = damage.cloned().unwrap_or_default();
    damage.sort_by_key(|r| (r.loc.x, r.loc.y));
    damage
}

#[test]
fn an_element_coming_or_going_damages_its_own_place_alone() {
    let wallpaper = Source::opaque(OUTPUT).at(0, 0);
    let window = Source::opaque((30, 30)).at(10, 10);
    let menu = Source::new((8, 20)).at(60, 5);
    let without = [window.clone(), wallpaper.clone()];
    let with = [menu, window, wallpaper];
    assert_eq!(damage(&without, &with), [rect(60, 5, 8, 20)]);
    assert_eq!(damage(&with, &without), [rect(60, 5, 8, 20)]);
}

#[test]
fn raising_an_element_over_many_damages_it_alone() {
    let wallpaper = Source::opaque(OUTPUT).at(0, 0);
    let [a, b, c] = [0, 30, 60].map(|x| Source::new((20, 20)).at(x, 0));
    let raised = Source::new((50, 10)).at(10, 5);
    let last = [a.clone(), b.clone(), c.clone(), raised.clone(), wallpaper.clone()];
    let next = [raised, a, b, c, wallpaper];
    assert_eq!(damage(&last, &next), [rect(10, 5, 50, 10)]);
    assert_eq!(damage(&next, &last), [rect(10, 5, 50, 10)]);
}

#[test]
fn one_of_two_instances_going_damages_its_place_alone() {
    let wallpaper = Source::opaque(OUTPUT).at(0, 0);
    let source = Source::new((20, 20));
    let (left, right) = (source.at(0, 0), source.at(50, 0));
    let both = [left.clone(), right.clone(), wallpaper.clone()];
    assert_eq!(damage(&both, &[left, wallpaper.clone()]), [rect(50, 0, 20, 20)]);
    assert_eq!(damage(&both, &[right, wallpaper]), [rect(0, 0, 20, 20)]);
}

#[test]
fn changes_under_an_opaque_element_are_no_damage() {
    let cover = Source::opaque((40, 40)).at(10, 10);
    let mut video = Source::opaque((60, 30));
    let last = [cover.clone(), video.at(0, 20)];
    video.draw(rect(20, 0, 10, 10), 2);
    assert_eq!(damage(&last, &[cover.clone(), video.at(0, 20)]), []);
    video.draw(rect(0, 0, 60, 30), 3);
    let beside = [rect(0, 20, 10, 30), rect(50, 20, 10, 30)];
    assert_eq!(damage(&last, &[cover.clone(), video.at(0, 20)]), beside);
    let moved = [rect(0, 20, 10, 30), rect(0, 50, 60, 1), rect(50, 20, 10, 30)];
    assert_eq!(damage(&last, &[cover, video.at(0, 21)]), moved);
}

#[test]
fn an_opaque_region_given_up_damages_what_it_hid() {
    let mut cover = Source::opaque((40, 40));
    let last = [
        cover.at(0, 0),
        Source::effect((10, 10)).at(20, 20),
        Source::new(OUTPUT).at(0, 0),
    ];
    cover.told = None;
    let next = [cover.at(0, 0), last[1].clone(), last[2].clone()];
    assert_eq!(damage(&last, &next), [rect(0, 0, 40, 40)]);
}

/// Whether the framebuffer effect in `next` captures again after `last`.
fn captures(last: &[Shown], next: &[Shown]) -> bool {
    let mut tracker = tracker();
    tracker.damage_output(1, last).unwrap();
    let (_, states) = tracker.damage_output(1, next).unwrap();
    let effect = next.iter().find(|e| e.is_framebuffer_effect()).unwrap();
    states
        .element_render_state(effect.id().clone())
        .unwrap()
        .needs_capture
}

#[test]
fn an_effect_captures_again_for_what_changes_below_it_alone() {
    let wallpaper = Source::opaque(OUTPUT).at(0, 0);
    let glass = Source::effect((40, 40)).at(0, 0);
    let item = Source::new((10, 10)).at(5, 5);
    let apart = Source::new((10, 10)).at(60, 5);
    let bare = [glass.clone(), wallpaper.clone()];
    let above = [item.clone(), glass.clone(), wallpaper.clone()];
    let below = [glass.clone(), item.clone(), wallpaper.clone()];
    let beside = [glass, apart, wallpaper];

    assert!(!captures(&bare, &above), "one appears above it");
    assert!(!captures(&above, &bare), "one above it goes");
    assert!(!captures(&bare, &beside), "one appears elsewhere");
    assert!(captures(&bare, &below), "one appears below it");
    assert!(captures(&below, &bare), "one below it goes");
    assert!(captures(&above, &below), "one moves below it");
    assert!(captures(&below, &above), "one moves above it");
}
