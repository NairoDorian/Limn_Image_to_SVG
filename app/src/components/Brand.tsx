import type { JSX } from "@solidjs/web";

/* Limn's mark (app/design/logo.svg, also the app icons): a fountain-pen nib drawing a
   Bezier curve, its anchors and handles showing, on a dark rounded square. */

let n = 0;

export function BrandMark(props: { size?: number; title?: string }): JSX.Element {
  const s = () => props.size ?? 28;
  const id = `bm${n++}`;
  return (
    <svg width={s()} height={s()} viewBox="0 0 1024 1024" role={props.title ? "img" : undefined} aria-label={props.title} aria-hidden={props.title ? undefined : "true"}>
      <defs>
        <linearGradient id={`${id}bg`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stop-color="#22262d" />
          <stop offset="1" stop-color="#121418" />
        </linearGradient>
        <linearGradient id={`${id}ink`} x1="0" y1="1" x2="1" y2="0">
          <stop offset="0" stop-color="#f7b64a" />
          <stop offset="1" stop-color="#f08a24" />
        </linearGradient>
      </defs>
      <rect width="1024" height="1024" rx="228" fill={`url(#${id}bg)`} />
      <path d="M206 790L330 330M700 420L566 862" stroke="#8d9097" stroke-width="16" stroke-linecap="round" opacity="0.85" />
      <path d="M206 790C330 330 566 862 700 420" fill="none" stroke={`url(#${id}ink)`} stroke-width="72" stroke-linecap="round" />
      <rect x="300" y="300" width="60" height="60" fill="#ece7de" />
      <rect x="536" y="832" width="60" height="60" fill="#ece7de" />
      <rect x="170" y="754" width="72" height="72" fill="#121418" stroke="#ece7de" stroke-width="16" />
      <g transform="translate(700 420)">
        <path d="M0 0L54 -156C74 -206 110 -226 148 -226L226 -148C226 -110 206 -74 156 -54Z" fill="#ece7de" />
        <path d="M0 0L104 -104" stroke="#121418" stroke-width="14" stroke-linecap="round" />
        <circle cx="112" cy="-112" r="22" fill="#121418" />
        <path d="M148 -226L226 -148L262 -184C276 -198 276 -220 262 -234L226 -270C212 -284 190 -284 176 -270Z" fill="#8d9097" />
      </g>
    </svg>
  );
}

export function Lockup(props: { size?: number }): JSX.Element {
  return (
    <span class="lockup" style={{ display: "inline-flex", "align-items": "center", gap: "8px" }}>
      <BrandMark size={props.size} title="Limn" />
      <span style={{ font: "700 13px/1 var(--font-ui)", "letter-spacing": "0.14em" }}>LIMN</span>
    </span>
  );
}
