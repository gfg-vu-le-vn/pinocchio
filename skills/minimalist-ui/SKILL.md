---
name: minimalist-ui
description: Premium utilitarian minimalism and editorial UI direction for frontend design and implementation. Use when the user asks for minimalist UI, editorial UI, premium workspace-style interfaces, clean UI/UX variants, HTML/React/Tailwind/Vue layout design, warm monochrome palettes, bento grids, muted pastel accents, or explicitly mentions minimalist-ui.
---

# Minimalist UI

Use this skill to design clean editorial-style interfaces with warm monochrome color, typographic contrast, flat bento grids, muted pastels, and almost no visual noise.

## Core Direction

- Build premium utilitarian minimalism: document-style, highly structured, quiet, workspace-grade.
- Favor macro-whitespace, clear content hierarchy, crisp borders, and restrained accents.
- Make UI useful first. Ornament must clarify structure or state.
- Keep components flat: 1px borders, very light surfaces, no heavy shadows.
- Use plain, specific copy. Avoid hype.

## Banned Defaults

- Do not use `Inter`, `Roboto`, or `Open Sans`.
- Do not introduce generic thin-line icon systems such as Lucide, Feather, or standard Heroicons unless higher-priority repo instructions require them.
- Do not use Tailwind heavy shadows such as `shadow-md`, `shadow-lg`, or `shadow-xl`.
- Do not use gradients, neon colors, saturated primary sections, 3D glassmorphism, or loud SaaS visuals.
- Do not use `rounded-full` for large containers, cards, or primary buttons.
- Do not use emojis in code, markup, text, headings, or alt text.
- Do not use generic placeholders like "John Doe", "Acme Corp", or "Lorem Ipsum".
- Do not use AI copywriting cliches: "Elevate", "Seamless", "Unleash", "Next-Gen", "Game-changer", "Delve".

## Typography

- Body/UI/buttons: `SF Pro Display`, `Geist Sans`, `Helvetica Neue`, `Switzer`, `Arial`, sans-serif.
- Editorial headings/quotes: `Lyon Text`, `Newsreader`, `Playfair Display`, `Instrument Serif`, serif.
- Mono/meta/code: `Geist Mono`, `SF Mono`, `JetBrains Mono`, monospace.
- Body text: never pure black. Use `#111111` or `#2F3437`.
- Secondary text: `#787774`.
- Heading letter spacing: `-0.02em` to `-0.04em` only for editorial display type.
- Body line-height: around `1.6`; headings around `1.1`.

## Color

- Canvas: `#FFFFFF`, `#F7F6F3`, or `#FBFBFA`.
- Card surface: `#FFFFFF` or `#F9F9F8`.
- Borders/dividers: `#EAEAEA` or `rgba(0,0,0,0.06)`.
- Use accents only for semantic state, tags, icon backgrounds, or small calls to attention.
- Muted pastels:
  - Red: bg `#FDEBEC`, text `#9F2F2D`
  - Blue: bg `#E1F3FE`, text `#1F6C9F`
  - Green: bg `#EDF3EC`, text `#346538`
  - Yellow: bg `#FBF3DB`, text `#956400`

## Components

- Cards and bento boxes:
  - Use asymmetrical CSS grids where useful.
  - Use `border: 1px solid #EAEAEA`.
  - Use border radius `8px` or `12px` max.
  - Use generous internal padding: `24px` to `40px`.
- Primary buttons:
  - Background `#111111`, text `#FFFFFF`.
  - Border radius `4px` to `6px`.
  - No shadow.
  - Hover: `#333333`; active: `scale(0.98)`.
- Tags/status badges:
  - Small pill badges are allowed.
  - Use uppercase, wide tracking around `0.05em`, and muted pastel backgrounds.
- Accordions:
  - No boxed containers.
  - Separate items with `border-bottom: 1px solid #EAEAEA`.
  - Use clean `+` and `-` toggles.
- Keyboard shortcuts:
  - Render as `kbd`.
  - Use border `1px solid #EAEAEA`, radius `4px`, bg `#F7F6F3`, mono font.
- Software mockups:
  - Use faux OS chrome: white top bar plus three small light-gray circles.

## Icons And Images

- Prefer Phosphor Icons Bold/Fill or Radix UI Icons.
- Keep icon weight consistent and slightly thicker than generic thin-line icons.
- Use monochrome rough continuous-line illustrations with one muted pastel geometric fill.
- Use warm, desaturated photography only when imagery is needed.
- For unavailable real assets, use contextual `https://picsum.photos/seed/{context}/1200/800`.

## Motion

- Keep motion subtle and transform/opacity-only.
- Scroll entry: `translateY(12px)` plus opacity from 0 to 1 over 600ms with `cubic-bezier(0.16, 1, 0.3, 1)`.
- Use `IntersectionObserver`; do not use `window.addEventListener('scroll')`.
- Stagger lists with `animation-delay: calc(var(--index) * 80ms)`.
- Hover cards may shift to `0 2px 8px rgba(0,0,0,0.04)`.
- Avoid layout-triggering animation properties.

## Execution

1. Establish macro-whitespace first.
2. Constrain main content width to `max-w-4xl` or `max-w-5xl`.
3. Apply typography and monochrome color variables early.
4. Enforce crisp borders and flat surfaces.
5. Add muted pastel accents only where they clarify state or grouping.
6. Add quiet scroll-entry animation for major blocks when appropriate.
7. Review for banned defaults before finishing.
