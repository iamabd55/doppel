# Doppel — Design System & Visual Direction

> Companion to the Doppel frontend brief. This file defines **how Doppel looks**; the brief defines **what it does**.
> Visual reference: the *Scholaro* landing page (lavender hero, soft gray cards, pill UI, big purple CTA banner, black footer with giant wordmark). We borrow its **hierarchy, formatting, rhythm and background effects**, not its content, and re-skin everything in **Doppel's logo colors**.

---

## 1. Design intent

| Principle | What it means in practice |
|---|---|
| **Photo first** | In the results workspace the image is the largest element. UI chrome is quiet, white/gray, never competes with the evidence. |
| **Evidence, not verdict** | A detector flag is a *lead to inspect*, never a conviction. Use amber/neutral statuses, never alarm-red, never "FORGED" / "AUTHENTIC". |
| **Soft, friendly, trustworthy** | Lavender gradients, rounded cards, pill buttons (the Scholaro feel) keep a technical tool approachable for students and journalists. |
| **The "twin" motif** | The logo is a quarter-circle with an offset ghost copy behind it. That *duplicate-offset* idea is Doppel's signature: reuse it in backgrounds, loaders, empty states and the CTA banner. |
| **Readable without color** | Every status badge pairs color with an icon and text. Every mask in the legend has a name, not just a swatch. |

---

## 2. Brand assets

- **Logo:** `doppel_transparent.png` (violet quarter-disc with a white serif "d", ghost lavender copy offset up-left, black serif wordmark).
- **Needed from the designer/dev:** SVG export of the logo in three variants:
  1. Full color (for light backgrounds)
  2. **White wordmark + violet/lavender mark** (for the dark footer and the purple CTA banner. The black wordmark disappears on dark backgrounds)
  3. Mark only (the "d" quarter-disc) for favicon, loader and app icon
- **Clear space:** at least the height of the "d" glyph on all sides. Minimum mark size 24 px, full lockup minimum 96 px wide.
- Do not recolor the mark, stretch it, or put the black wordmark on purple.

---

## 3. Color

Colors are sampled from the logo (verify with an eyedropper on the final SVG and adjust `primary-600` if needed).

### 3.1 Brand

| Token | Hex | Use |
|---|---|---|
| `primary-900` | `#2A0A73` | Deep text-on-lavender, pressed states on dark |
| `primary-800` | `#3A0C9A` | CTA banner gradient end |
| `primary-700` | `#4A0FC4` | Button hover / pressed |
| **`primary-600`** | **`#5B14EB`** | **Logo violet. Primary buttons, links, active states, key icons** |
| `primary-500` | `#7A3FF0` | Gradient start, focus accents |
| `primary-400` | `#9C73F4` | Illustrations, secondary strokes |
| **`primary-300`** | **`#C4A8F5`** | **Logo lavender (the ghost copy). Decorative shapes, badges on dark** |
| `primary-200` | `#DCCDFA` | Hero gradient top, borders on tinted surfaces |
| `primary-100` | `#EDE5FD` | Icon chips, tag pills, selected rows |
| `primary-50` | `#F6F2FE` | Subtle section tint |

### 3.2 Neutrals

| Token | Hex | Use |
|---|---|---|
| `ink` | `#0B0B0F` | Headings, logo wordmark, footer background |
| `text` | `#3D3A4A` | Body text |
| `text-muted` | `#6B6778` | Captions, helper text (≥ 4.5:1 on white) |
| `border` | `#E8E4F0` | Hairlines, input borders |
| `surface` | `#F6F5F8` | Feature cards (the Scholaro soft-gray tiles) |
| `surface-2` | `#EFEDF3` | Hover on cards, inactive tracks |
| `canvas` | `#FFFFFF` | Page background |
| `viewer-bg` | `#14121B` | Image viewer backdrop (dark so photos read accurately) |

### 3.3 Status (restrained, always paired with icon + text)

| Token | Hex | Badge text | Notes |
|---|---|---|---|
| `flag` | `#B45309` on `#FEF3C7` | **Flagged** (flag icon) | Amber = "look closer", not "guilty" |
| `clear` | `#475569` on `#EEF2F6` | **Not flagged** (circle-minus icon) | Neutral gray-blue. Never green, to avoid implying "authentic" |
| `empty` | `#5B14EB` on `#EDE5FD` | **No region to display** (dashed-square icon) | For flagged-but-empty-mask |
| `error` | `#B42318` on `#FEE4E2` | Error banners only | Used for failures, never for detector results |
| `info` | `#1D4ED8` on `#DBEAFE` | Server busy / limits info | |

### 3.4 Mask overlay colors

Overlays sit on user photos, so they must **not** be brand purple (it would blend with the UI and many photos). Each detector gets its own hue plus an outline style so it is distinguishable without color.

| Mask | Fill (at 100% opacity control) | Outline | Legend label |
|---|---|---|---|
| **Fusion result (default view)** | `#FFB020` amber | solid 2 px | "Highlighted region (selected rule)" |
| DCT | `#14B8A6` teal | dashed | "DCT: similar blocks" |
| SIFT | `#F43F5E` rose | dotted | "SIFT: matched features" |
| DOA-GAN | `#3B82F6` blue | dash-dot | "DOA-GAN: estimated duplicate area" |

Default overlay opacity **55%**, adjustable 0–100% via slider. Always draw a 1–2 px outline around mask regions so thin regions stay visible at any opacity.

### 3.5 Signature gradients

```css
--grad-hero:   linear-gradient(180deg, #D9C8FA 0%, #E9DFFC 42%, #F8F5FE 100%);
--grad-hero-glow: radial-gradient(60% 50% at 50% 0%, rgba(122,63,240,.28) 0%, rgba(122,63,240,0) 70%);
--grad-cta:    linear-gradient(135deg, #7A3FF0 0%, #5B14EB 48%, #3A0C9A 100%);
--grad-card-tint: linear-gradient(160deg, #EDE5FD 0%, #C4A8F5 100%); /* the tinted image card in the feature grid */
```

---

## 4. Typography

| Role | Font | Weight | Notes |
|---|---|---|---|
| Display + UI | **Plus Jakarta Sans** (fallback: Urbanist, Inter, system-ui) | 500 / 600 / 700 | Geometric sans like the reference headings |
| Numbers & scores | **JetBrains Mono** | 500 | Mask area score, stats, file sizes |
| Accent (optional) | **Fraunces** (italic) | 500 | One emphasized word per hero/section heading, echoing the logo's serif. Use sparingly, max once per screen |

### Scale (desktop → mobile)

| Style | Size / line-height | Weight | Tracking |
|---|---|---|---|
| Display (hero H1) | 64/68 → 38/42 | 700 | -0.02em |
| H2 (section title) | 44/50 → 30/36 | 700 | -0.02em |
| H3 (card title) | 22/28 → 20/26 | 600 | -0.01em |
| Body L | 18/28 | 400 | 0 |
| Body | 16/26 | 400 | 0 |
| Caption | 13/20 | 500 | 0.01em |
| Overline / tag | 12/16 | 600 | 0.06em, uppercase |

Headings are **centered with a deliberate two-line break** on landing sections (as in the reference: "Everything You Need for / Better Learning"). Left-aligned inside the app workspace.

---

## 5. Shape, spacing, elevation

- **Radius:** `pill 999px` (buttons, nav, tags, badges) · `card 20px` · `panel 28px` · `hero container 32px` · `input 14px`.
- **Spacing scale (px):** 4 · 8 · 12 · 16 · 24 · 32 · 48 · 64 · 96 · 128.
- **Section rhythm:** 96–128 px vertical padding on desktop, 56–72 px on mobile.
- **Max content width:** 1200 px (landing), 1440 px (results workspace). Page gutters 24 px desktop, 16 px mobile.
- **Elevation:** very soft, tinted shadows (never harsh black).
  - `shadow-sm`: `0 1px 2px rgba(42,10,115,.06)`
  - `shadow-md`: `0 8px 24px rgba(42,10,115,.08)`
  - `shadow-lg`: `0 24px 64px rgba(42,10,115,.16)` (floating cards over the hero, like the calendar/progress cards around the phones in the reference)
- **Borders:** 1 px `border`, used on inputs and on white cards over tinted backgrounds.

---

## 6. Background effects & decorative elements

These recreate the reference's atmosphere using the Doppel "twin" idea.

1. **Rounded hero container.** The hero is not full-bleed. It is a rounded (32 px) lavender-gradient panel inset 24 px from the viewport edge, containing the nav bar, headline, upload card and floating cards (exactly the Scholaro structure).
2. **Twin quarter-arcs (replaces the reference's wireframe spheres).** In the hero's left and right corners, place large concentric quarter-circle arcs drawn as 1.5 px strokes in `primary-400` at 35% opacity, each arc duplicated and offset ~14 px up-left in `primary-300`. This directly echoes the logo. Mirror them on the right. Slow parallax (≤ 12 px) on scroll.
3. **Soft glow.** `--grad-hero-glow` behind the headline for depth.
4. **Floating evidence cards.** Two to three small white cards (`shadow-lg`, radius 20) overlap the hero's lower edge, replacing the reference's calendar/progress widgets:
   - a mini detector row ("SIFT · Flagged")
   - a mini mask legend chip
   - a mini "Original ⇄ Overlay" toggle
   These are static illustrations, slightly rotated (±2°), and must be marked `aria-hidden`.
5. **Hero showcase image.** Below the upload card, show a **sample photo with an amber mask overlay and its twin region highlighted** inside a device-agnostic browser-frame mockup (replaces the phone mockups). Use a license-free image.
6. **Section dividers:** none. Sections alternate white and `primary-50`/`surface`, separated by whitespace only.
7. **CTA banner.** Large rounded (32) `--grad-cta` panel with the white logo lockup, headline, and a cropped product screenshot bleeding off the right edge (as the phone does in the reference). Add the twin quarter-arc in `primary-300` at 25% opacity in the bottom-left corner.
8. **Footer.** `ink` background, 4-column link layout, and a **giant "Doppel" wordmark** cropped at the bottom edge (reference footer). Render it in white at ~100% width; optionally fill the "d" mark in `primary-600`.

Motion for these elements: see §10. Everything decorative is `aria-hidden` and `pointer-events: none`.

---

## 7. Components

### 7.1 Buttons (all pill-shaped, min height 48 px; 40 px in dense toolbars)

| Variant | Style |
|---|---|
| **Primary** | `primary-600` fill, white text, `shadow-sm`; hover `primary-700`; pressed `primary-800`; disabled `primary-200` fill with `primary-700` at 50% text |
| **Secondary (dark)** | `ink` fill, white text (the "Download App" button in the reference). Use for "Try a sample image" |
| **Tertiary (outline)** | White fill, 1 px `border`, `ink` text (the "View Screens" button). Use for "Methodology" |
| **Ghost** | No fill, `primary-600` text, underline on hover. For "Learn more →" links in cards |
| **Icon button** | 40 px circle, `surface` fill, used for zoom/fit/reset |

Focus ring (all interactive): `0 0 0 3px #fff, 0 0 0 5px #5B14EB`. Never remove it.
Loading state: label swaps to "Analyzing…", spinner (the twin-arc loader, §10) replaces the icon, button is `aria-disabled`, ignores clicks.

### 7.2 Navigation bar

- Floating pill inside the hero container, white at 70% with backdrop blur, 1 px white-60% border.
- Left: Doppel logo. Center: segmented pill links **Home · How it works · Detectors · Methodology** (active link = white pill with `primary-600` text, as "Home" in the reference). Right: primary button **Analyze image** (scrolls to / focuses the upload area).
- Mobile: logo + hamburger; sheet menu with large tap targets.
- In the results workspace, collapse to a slim top bar: logo, "Analyze another image", "Methodology".

### 7.3 Tag pill (overline)

Small `primary-100` pill with `primary-700` 12 px text above section headings ("Exam Results", "Why Choose Us" in the reference). Examples: **Detectors**, **Fusion rules**, **Methodology**.

### 7.4 Feature / info card (the soft-gray tile)

- `surface` fill, radius 20, padding 24, no border, no shadow.
- Top: 40 px rounded-square icon chip (`primary-100` bg, `primary-600` icon).
- Title (H3), 2–3 line description (Body, `text-muted`), ghost link "Learn more →".
- Hover: `surface-2`, translateY(-2px).
- One tile in the grid may be the **tinted image card** (`--grad-card-tint`) holding an illustration, like the central phone tile in the reference.

### 7.5 Upload area (the hero's main action)

- White card, radius 28, `shadow-lg`, 1.5 px **dashed** `primary-300` border, 560–720 px wide, centered below the headline. It must be visible without scrolling at 1440×900.
- Contents (empty): twin-arc upload icon, "**Drop an image here** or **browse**", caption "JPG, PNG or WebP · up to 10 MiB · max 4,096 px on the longest side" (read values from `/capabilities`).
- States: **hover/drag-over** (border solid `primary-600`, fill `primary-50`, text "Release to upload"), **file selected** (image preview thumbnail up to 320 px tall, filename, dimensions, size, "Replace" and "Remove" ghost buttons, primary **Analyze image** button below), **invalid** (border `error`, inline message per §9).
- Entire area is a `<label>` / button reachable by keyboard; Enter/Space opens the file picker.

### 7.6 Image viewer

- Dark `viewer-bg` stage, radius 20, fills available height (min 480 px desktop).
- Toolbar (floating pill, bottom center, white 85% blur): **Original | Overlay** segmented toggle · **Opacity** slider (0–100) · Zoom − / + · **Fit** · **100%** · Fullscreen.
- Pan with drag, zoom with wheel/pinch/`+ −` keys, `0` = fit, `O` = toggle original/overlay (shortcut hints in tooltips).
- Mask legend sits top-left inside the viewer as a collapsible card (§3.4). Always visible by default.
- Aspect ratio comes from API width/height; never crop.

### 7.7 Status badge

Pill, 28 px high, icon (16 px) + text. Variants per §3.3. Never color-only. Use `role="status"` where it updates live.

### 7.8 Detector card (DCT · SIFT · DOA-GAN)

Row-card on `surface`, radius 20:

```
[icon chip] DCT                                   [Flagged badge]
            Compares overlapping image blocks to find similar patches.
            [ View mask ]  (toggle chip, becomes "Viewing" when active)
```
Selecting **View mask** swaps the overlay in the viewer and highlights the card with a 2 px `primary-600` border. DOA-GAN additionally shows **Mask area score** in mono type under an "Advanced" disclosure with the helper text "How much of the model's output passed its pixel cutoff. Not a probability that the photo was forged."

### 7.9 Fusion selector

Segmented list (radio group) of five rules, each with the label from the brief (**DCT or SIFT · Default**, **DCT and SIFT**, **Any detector**, **Majority vote**, **Classical + DOA-GAN**). Below it, a card showing: rule decision badge, one-sentence plain-language logic, and a mini truth strip ("DCT ✓  SIFT ✗  DOA-GAN ✗ → Flagged"). Changing the rule instantly swaps decision + mask with a 150 ms crossfade.

### 7.10 Summary card

Top of the results panel. Contains: headline (Possible copy-move detected / No copy-move detected / Flagged with no visible highlight), status badge, one sentence from the brief copy, and the active rule chip ("Rule: DCT or SIFT · Default"). Amber left accent bar (4 px) when flagged, neutral when not. Never a big red banner or a percentage.

### 7.11 Stat tile (About page)

`surface` card with large mono number and caption, like the "10,000+ Students Managed" stack in the reference:

| Number | Caption |
|---|---|
| 7,564 | CASIA2 held-out images tested |
| 57.03% | Forged images detected (DCT or SIFT) |
| 1.98% | Authentic images flagged (DCT or SIFT) |
| 58.79% / 3.66% | Recall / false-alarm rate when DOA-GAN is added |

Add a short note: "These are benchmark results, not a guarantee for any single photo."

### 7.12 Step card

Numbered purple circle (`primary-100` bg, `primary-700` number), title, description. Used in "How it works" and for the numbered items beside the phone screenshot in the reference's "Monitor Student Results" section.

---

## 8. Page layouts

### 8.1 Landing / Upload (maps to the reference's full page)

| # | Section | Reference counterpart | Doppel content |
|---|---|---|---|
| 1 | **Hero container**: floating nav, centered H1, subline, two buttons, showcase image, floating cards, twin-arc background | Smart School Management hero | H1: "Spot the **duplicates** hiding in a photo." (Fraunces italic on *duplicates*). Sub: "Doppel checks images for copy-move editing and shows you the evidence." **Upload card replaces the "Download App" buttons as the primary action** (see wireframe) |
| 2 | **How it works** (centered title + 3 step cards) | "Everything You Need…" grid | Upload → Analyze → Review the highlighted regions |
| 3 | **Detectors grid** (2×2 tiles around a tinted image tile) | Feature grid with the central phone tile | DCT, SIFT, DOA-GAN cards + a tinted center tile showing a mask overlay example. Link: "Explore detectors →" |
| 4 | **Split feature: results preview** (large screenshot left, tag + title + 2 numbered points right) | "Monitor Student Results with Ease" | Tag "Results". Points: **See the evidence** (overlay + legend) · **Compare rules** (five fusion rules) |
| 5 | **Why it works this way** (text left, stat tile stack + image right) | "Empowering Schools…" with stats | Benchmark stat tiles from §7.11 and a "Read the methodology" button |
| 6 | **Limits & honesty** (replaces testimonials) | Testimonial carousel | 3 cards: "A flag is a lead, not proof", "Missed duplications are still possible", "Other edits aren't covered". *Do not invent testimonials or user counts.* |
| 7 | **CTA banner** (purple gradient, cropped screenshot) | "Trusted Schools & Students in One Place" | "Check an image now." with **Analyze image** (white button) and **Methodology** (outline) |
| 8 | **Footer** (black, 4 columns + giant wordmark) | Scholaro footer | Columns: Product (Analyze, Detectors, Fusion rules), Resources (Methodology, Evaluation report, Limits), Project (University DIP lab project, contact). Giant "Doppel" at the bottom |

Hero wireframe (desktop):

```
┌───────────────────────── rounded lavender container ─────────────────────────┐
│  [logo]        ( Home | How it works | Detectors | Methodology )  [Analyze]  │
│                                                                              │
│  ◜ twin arcs                Spot the duplicates                  twin arcs ◝ │
│                            hiding in a photo.                                │
│              Doppel checks images for copy-move editing…                     │
│                                                                              │
│            ┌──────────────────────────────────────────────┐                  │
│            │   ⬆  Drop an image here or browse            │  ← upload card   │
│            │   JPG · PNG · WebP · up to 10 MiB            │                  │
│            │   [ Analyze image ]  [ Try a sample ]        │                  │
│            └──────────────────────────────────────────────┘                  │
│  [SIFT · Flagged]   ┌────── browser-frame showcase ──────┐  [Legend chip]   │
│  floating card      │  photo + amber mask + twin region  │  floating card   │
└─────────────────────└────────────────────────────────────┘───────────────────┘
```

At 1440×900 the upload card and its button must sit above the fold; the showcase image may bleed below.

### 8.2 Analysis in progress

- The upload card morphs into a **preview card**: the user's photo stays visible and dimmed slightly (80%), with a scanning shimmer band sweeping across it (indeterminate).
- Status line with the twin-arc spinner: "Checking for duplicated regions…" (`aria-live="polite"`). No percentage, no fake progress bar.
- Analyze button disabled ("Analyzing…"). "Cancel" ghost button optional.
- On failure: preview stays, inline error card (§9) with **Try again** and **Choose a different image**.

### 8.3 Results workspace (the app screen)

Desktop (≥1024 px): two columns inside a 1440 px container.

```
┌──────────────────────────────────────────────────────────────────────────┐
│ [logo]                         Methodology     [ ⟲ Analyze another image ]│
├──────────────────────────────────────────┬───────────────────────────────┤
│                                          │  Summary card                 │
│              IMAGE VIEWER                │  [Flagged] Possible copy-move │
│   (dark stage, legend top-left)          │  detected. Review the…        │
│                                          │  Rule: DCT or SIFT · Default  │
│                                          ├───────────────────────────────┤
│  ( Original | Overlay )  opacity ──●──   │  Detectors                    │
│  ( − + Fit 100% ⛶ )                      │   DCT      [Flagged]  View    │
│                                          │   SIFT     [Not flagged] View │
│                                          │   DOA-GAN  [Flagged]  View    │
│                                          ├───────────────────────────────┤
│                                          │  Fusion rules (radio list)    │
│                                          │  Selected rule: decision +    │
│                                          │  plain-language logic         │
│                                          │  ▸ Advanced: Mask area score  │
└──────────────────────────────────────────┴───────────────────────────────┘
```
- Viewer column ≈ 62%, panel ≈ 38%; the panel scrolls independently, viewer stays sticky.
- **Mobile:** stack in this order: Summary card → Viewer (with toolbar underneath) → Detectors → Fusion → Advanced. Toolbar compacts to icons; panel sections are accordions.
- Result variants (all share this layout): **Flagged** (amber summary), **Not flagged** (neutral summary with the "other edits are still possible" copy), **Flagged with empty mask** (dashed-square badge, viewer shows original with a note card: "This rule flagged the image, but it produced no region to display."), plus a disabled overlay toggle in that case.

### 8.4 About / Methodology

Single-column article (max 760 px) with a sticky table of contents on desktop. Sections: *What is copy-move forgery?* (with a small before/after illustration using the twin motif) · *How the detectors work together* (three detector cards + fusion rules table) · *What a highlighted region means* · *Benchmark results* (stat tiles) · *Limits of this tool* · link button **Full evaluation report**. Same tinted tag pills and soft cards as the landing page.

---

## 9. Error states

Pattern: inline card above the Analyze button (or toast for transient ones), `error`/`info` tint, icon, **title**, **one-line cause**, **action**. The preview stays whenever a file exists.

| State | Title | Message | Primary action | Variant |
|---|---|---|---|---|
| Unsupported format | "That file type isn't supported" | "Use a JPG, PNG or WebP image." | Choose another image | error |
| Oversized image | "This image is too large" | "Keep it under 10 MiB, 2 million pixels and 4,096 px on the longest side." (use live values) | Choose another image | error |
| Unreadable file | "We couldn't read this image" | "The file may be damaged. Try exporting it again." | Choose another image | error |
| Server busy | "Doppel is busy right now" | "Your image is fine. Wait a moment and try again." | Try again | info |
| Server unavailable | "Doppel can't be reached" | "Check your connection or try again shortly." | Try again | error |

Client-side validation (type, size) runs before upload, with the same copy.

---

## 10. Motion

| Element | Behavior | Duration / easing |
|---|---|---|
| Page sections | Fade + rise 16 px on scroll into view, once | 400 ms, `cubic-bezier(.2,.7,.2,1)` |
| Cards hover | translateY(-2px) + shadow-md | 150 ms ease-out |
| Hero arcs | Slow parallax drift | scroll-linked, ≤ 12 px |
| Floating cards | Gentle float ±6 px loop | 6 s ease-in-out infinite |
| **Twin-arc loader** | Two quarter-arcs (violet + lavender) rotate, the lavender one trailing by ~14° | 1.2 s linear infinite |
| Scan shimmer | Soft lavender gradient band sweeps over preview | 1.6 s ease-in-out infinite |
| Mask swap / rule change | Crossfade | 150 ms |
| Overlay toggle | Opacity tween | 120 ms |

Respect `prefers-reduced-motion: reduce`: disable parallax, floating, shimmer and rise-on-scroll. Keep a static loader indicator plus the status text.

---

## 11. Responsive behavior

| Breakpoint | Layout |
|---|---|
| ≥ 1280 | Full desktop layout, 1200/1440 containers |
| 1024–1279 | Same as desktop with tighter gutters; panel 40% |
| 768–1023 | Hero cards drop to one row below the showcase; results stack (viewer on top, panel below) |
| < 768 | Single column; nav collapses; floating hero cards hidden (keep the showcase); feature grid becomes 1 column; footer wordmark scaled to full width; upload card full-bleed with 16 px margin |

Minimum tap target 44×44 px on touch. The viewer supports pinch-zoom and two-finger pan on mobile; the toolbar stays reachable above the home indicator.

---

## 12. Accessibility

- WCAG 2.2 AA: text contrast ≥ 4.5:1 (check `primary-600` on white ≈ 7:1; `text-muted` on `surface` ≥ 4.5:1), UI components ≥ 3:1.
- Status never conveyed by color alone (icon + text on every badge, patterned outlines on masks).
- Full keyboard path: nav → upload → Analyze → viewer toolbar → detector rows → fusion radios. Visible focus ring everywhere.
- Viewer: `role="img"` with an `aria-label` like "Uploaded photo with highlighted regions for the selected rule"; toggle state announced; shortcuts documented in tooltips.
- Analysis status and errors announced via `aria-live`.
- Decorative elements (arcs, floating cards) are `aria-hidden`.
- Use real headings in order (one H1 per page).

---

## 13. Implementation notes (Next.js)

Suggested Tailwind theme extension:

```js
// tailwind.config.js (excerpt)
theme: {
  extend: {
    colors: {
      primary: {
        50:'#F6F2FE',100:'#EDE5FD',200:'#DCCDFA',300:'#C4A8F5',400:'#9C73F4',
        500:'#7A3FF0',600:'#5B14EB',700:'#4A0FC4',800:'#3A0C9A',900:'#2A0A73',
      },
      ink:'#0B0B0F', surface:{DEFAULT:'#F6F5F8',2:'#EFEDF3'}, border:'#E8E4F0',
      mask:{ fusion:'#FFB020', dct:'#14B8A6', sift:'#F43F5E', doa:'#3B82F6' },
    },
    borderRadius:{ card:'20px', panel:'28px', hero:'32px' },
    boxShadow:{
      sm:'0 1px 2px rgba(42,10,115,.06)',
      md:'0 8px 24px rgba(42,10,115,.08)',
      lg:'0 24px 64px rgba(42,10,115,.16)',
    },
    fontFamily:{
      sans:['"Plus Jakarta Sans"','Urbanist','Inter','system-ui','sans-serif'],
      mono:['"JetBrains Mono"','ui-monospace','monospace'],
      serif:['Fraunces','Georgia','serif'],
    },
  },
}
```

- Keep masks as separate PNGs in browser state; overlay with CSS `mix-blend-mode: normal` and `opacity`, tinted via an SVG/CSS mask so the legend colors apply.
- Build reusable components named in the brief: `UploadArea`, `ImageViewer`, `DetectorCard`, `FusionSelector`, `StatusBadge`, plus `SummaryCard`, `StatTile`, `TwinArcLoader`, `TwinArcBackground`.
- No accounts, history or gallery screens (v1). "Analyze another image" clears all state.

---

## 14. Do / Don't

| Do | Don't |
|---|---|
| Keep the photo the largest element on results screens | Let decorative lavender gradients leak into the viewer area |
| Use amber/neutral statuses with text labels | Use red/green "fake vs. real" styling |
| Reuse the offset-twin motif sparingly and consistently | Add random 3D spheres, stock phone mockups or fake testimonials |
| Show real benchmark numbers with context | Show the DOA-GAN score as a "% chance of forgery" |
| Keep the upload action above the fold on desktop | Hide the primary action below the showcase |

---

## 15. Deliverables checklist (for the designer)

- [ ] Logo SVG variants (full color, white wordmark, mark only)
- [ ] Desktop + mobile: Landing/Upload, Analysis in progress, Results (flagged, not flagged, flagged-empty-mask), Methodology
- [ ] All five error states
- [ ] Components: nav, buttons, upload area (all states), image viewer + toolbar + legend, detector card, fusion selector, status badges, summary card, stat tile, step card, footer
- [ ] Twin-arc background asset (SVG), loader animation (Lottie or CSS)
- [ ] Light-weight style guide matching tokens in this file
