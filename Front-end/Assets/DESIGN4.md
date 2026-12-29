---
name: Obsidian Nexus
colors:
  surface: '#11131b'
  surface-dim: '#11131b'
  surface-bright: '#373942'
  surface-container-lowest: '#0c0e16'
  surface-container-low: '#191b23'
  surface-container: '#1d1f27'
  surface-container-high: '#282a32'
  surface-container-highest: '#32343d'
  on-surface: '#e1e2ed'
  on-surface-variant: '#c3c6d7'
  inverse-surface: '#e1e2ed'
  inverse-on-surface: '#2e3039'
  outline: '#8d90a0'
  outline-variant: '#434655'
  surface-tint: '#b4c5ff'
  primary: '#b4c5ff'
  on-primary: '#002a78'
  primary-container: '#2563eb'
  on-primary-container: '#eeefff'
  inverse-primary: '#0053db'
  secondary: '#b7c8e1'
  on-secondary: '#213145'
  secondary-container: '#3a4a5f'
  on-secondary-container: '#a9bad3'
  tertiary: '#ffb596'
  on-tertiary: '#581e00'
  tertiary-container: '#bc4800'
  on-tertiary-container: '#ffede6'
  error: '#ffb4ab'
  on-error: '#690005'
  error-container: '#93000a'
  on-error-container: '#ffdad6'
  primary-fixed: '#dbe1ff'
  primary-fixed-dim: '#b4c5ff'
  on-primary-fixed: '#00174b'
  on-primary-fixed-variant: '#003ea8'
  secondary-fixed: '#d3e4fe'
  secondary-fixed-dim: '#b7c8e1'
  on-secondary-fixed: '#0b1c30'
  on-secondary-fixed-variant: '#38485d'
  tertiary-fixed: '#ffdbcd'
  tertiary-fixed-dim: '#ffb596'
  on-tertiary-fixed: '#360f00'
  on-tertiary-fixed-variant: '#7d2d00'
  background: '#11131b'
  on-background: '#e1e2ed'
  surface-variant: '#32343d'
typography:
  display-lg:
    fontFamily: Hanken Grotesk
    fontSize: 48px
    fontWeight: '700'
    lineHeight: 56px
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Hanken Grotesk
    fontSize: 32px
    fontWeight: '600'
    lineHeight: 40px
    letterSpacing: -0.01em
  headline-lg-mobile:
    fontFamily: Hanken Grotesk
    fontSize: 28px
    fontWeight: '600'
    lineHeight: 36px
  headline-md:
    fontFamily: Hanken Grotesk
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
  body-lg:
    fontFamily: Inter
    fontSize: 18px
    fontWeight: '400'
    lineHeight: 28px
  body-md:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 24px
  body-sm:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '400'
    lineHeight: 20px
  label-md:
    fontFamily: JetBrains Mono
    fontSize: 14px
    fontWeight: '500'
    lineHeight: 16px
    letterSpacing: 0.05em
  label-sm:
    fontFamily: JetBrains Mono
    fontSize: 12px
    fontWeight: '500'
    lineHeight: 14px
    letterSpacing: 0.05em
rounded:
  sm: 0.125rem
  DEFAULT: 0.25rem
  md: 0.375rem
  lg: 0.5rem
  xl: 0.75rem
  full: 9999px
spacing:
  base: 4px
  xs: 8px
  sm: 16px
  md: 24px
  lg: 40px
  xl: 64px
  container-max: 1440px
  gutter: 24px
---

## Brand & Style

This design system is engineered for high-stakes enterprise environments where precision, focus, and technical authority are paramount. The brand personality is **Elite, Methodical, and Resilient**, catering to power users who require prolonged focus without visual fatigue.

The design style is a sophisticated blend of **Minimalism** and **Glassmorphism**, specifically optimized for deep-space environments. It utilizes a "Dark Layering" approach where depth is communicated through subtle shifts in surface luminosity and frosted translucent overlays rather than traditional lighting. The aesthetic evokes the feel of a premium command center—utilitarian yet undeniably high-end.

**Key Visual Principles:**
- **Zero-Glance Clarity:** Information hierarchy is strictly enforced through high-contrast typography against ink-dark backgrounds.
- **Controlled Luminance:** Vibrant colors are reserved strictly for data points and interactive signals to prevent cognitive overload.
- **Submerged Depth:** UI elements appear to be etched into or floating slightly above the deep charcoal void, using glass-like properties to maintain context.

## Colors

The palette is centered on a **Deep Space** foundation, utilizing `#0a0a0c` to provide an infinite canvas that maximizes the screen's contrast ratio and reduces eye strain.

- **Primary Blue (#2563eb):** This is the single source of action. It is used exclusively for primary calls-to-action, active states, and critical paths.
- **Surface Strategy:** We use a tiered charcoal system. Backgrounds are the darkest, while containers and cards use `#111114` or translucent variants to "lift" content.
- **Functional Grays:** Text follows a strict hierarchy. Pure white (`#ffffff`) is reserved for headlines to ensure maximum impact, while `#94a3b8` (Slate-400) provides a legible but low-energy secondary layer for body text and metadata.
- **Border Treatments:** Borders are never solid neutral; they use a white alpha channel (`rgba(255, 255, 255, 0.08)`) to allow underlying colors to subtly bleed through, creating a sense of integration rather than isolation.

## Typography

The typography system is designed for high-density information environments.

- **Headlines (Hanken Grotesk):** Chosen for its sharp, contemporary geometry. It feels engineered and precise. Headlines use tight letter-spacing to maintain a dense, authoritative block feel.
- **Body (Inter):** The industry standard for readability in SaaS interfaces. It provides a neutral, highly legible experience for long-form data and documentation.
- **Technical Labels (JetBrains Mono):** Used for metadata, status tags, and code-like data values. This font adds a "system-level" aesthetic, signaling to the user when they are looking at raw parameters or system outputs.
- **Hierarchy Rule:** Always use `text-primary` (White) for Display and Headline-LG roles to anchor the page.

## Layout & Spacing

The layout utilizes a **Fixed Grid** model for enterprise dashboards to ensure data columns remain predictable and scannable across ultra-wide monitors.

- **Grid System:** A 12-column grid with a 1440px max-width. For larger screens, the content centers with significant horizontal margins to keep the eye focused.
- **The 4px Rhythm:** All spacing is a multiple of 4px. Use `sm (16px)` for internal card padding and `md (24px)` for gutters between major UI components.
- **Mobile Adaptation:** On mobile, margins shrink to `sm (16px)` and columns collapse to a single stack. Complex data tables should transition to a "card-list" format to maintain legibility.

## Elevation & Depth

In this dark-mode system, elevation is not expressed through heavy shadows, but through **Luminance and Blur**.

- **Level 0 (Background):** `#0a0a0c`. The base layer.
- **Level 1 (Cards/Surfaces):** `#111114` with a 1px solid border of `rgba(255, 255, 255, 0.08)`.
- **Level 2 (Modals/Overlays):** A glassmorphic treatment using `rgba(20, 20, 24, 0.8)` background color with a `blur(12px)` backdrop filter. This creates a "frosted" effect that keeps the background context visible while isolating the foreground task.
- **Shadows:** Use only one shadow style for floating elements (menus/tooltips): A large, 40px blur with 25% opacity black (`#000000`) to create a soft "void" behind the element, separating it from the dark background.

## Shapes

The shape language is **Soft (0.25rem)**, reflecting an industrial and architectural feel. 

- **Standard Elements:** Buttons, inputs, and small chips use a 4px (0.25rem) radius.
- **Large Elements:** Cards and containers use an 8px (0.5rem) radius.
- **Interactive States:** Hovering over list items or menu links should trigger a subtle 4px rounded background highlight.
- **Strictness:** Avoid pill shapes or large circles (unless for avatars) to maintain the professional, engineered aesthetic of the system.

## Components

- **Buttons:** Primary buttons are solid `#2563eb` with white text. Secondary buttons are "Ghost" style: transparent background with the standard white-alpha border and white text.
- **Input Fields:** Backgrounds should be slightly darker than the surface they sit on or use a subtle `rgba(255, 255, 255, 0.03)`. The focus state is a 1px solid `#2563eb` border with a very soft blue outer glow.
- **Cards:** Use Level 1 elevation (Section 5). Headlines inside cards should always be `#ffffff`.
- **Status Chips:** Use high-chroma colors (Emerald for Success, Rose for Error) but desaturate them by 20% compared to a light-mode palette to prevent "vibrating" against the dark background. Use a subtle background tint of the status color at 10% opacity.
- **Navbars:** These should utilize the glassmorphic blur effect (`Level 2`) and remain pinned to the top, creating a constant sense of orientation as content scrolls beneath.
- **Data Tables:** Use horizontal dividers only, using the standard `border_hex`. No vertical lines. Header rows use `label-sm` typography for a technical, disciplined look.