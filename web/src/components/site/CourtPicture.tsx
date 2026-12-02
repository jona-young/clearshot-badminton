// The framed court drawing from the landing page design (docs/brand/website/index.html):
// a match video frame with the players boxed and the shuttle's path traced in Volt.
export function CourtPicture() {
  return (
    <div className="relative pt-9">
      <p className="absolute top-0 right-2 rotate-[4deg] font-marker text-xl lowercase">that&apos;s your smash ↓</p>
      <div className="rotate-1 rounded-[22px] border-[3px] border-foreground bg-white p-2.5 shadow-[8px_8px_0_var(--foreground)]">
        <svg
          viewBox="0 0 560 360"
          className="block h-auto w-full"
          role="img"
          aria-label="Match video with the shuttle and players tracked"
        >
          <rect width="560" height="360" rx="16" fill="#1E5E47" />
          <g fill="none" stroke="#FFFFFF" strokeOpacity="0.75" strokeWidth="3">
            <path d="M90 330L470 330L400 60L160 60Z" />
            <path d="M112 330L178 60M448 330L382 60M280 330V60M103 295H457M143 140H417M133 175H427" />
          </g>
          <path d="M118 205H442" stroke="#FFFFFF" strokeWidth="6" />
          <path d="M118 205V160M442 205V160M118 160H442" stroke="#FFFFFF" strokeOpacity="0.5" strokeWidth="2" />
          <rect x="160" y="215" width="70" height="110" rx="6" fill="none" stroke="#FFFFFF" strokeWidth="2.5" strokeDasharray="6 5" />
          <rect x="160" y="196" width="34" height="18" rx="4" fill="#FFFFFF" />
          <text x="167" y="209" fontFamily="var(--font-space-mono), monospace" fontSize="12" fontWeight="700" fill="#0B1220">
            P1
          </text>
          <rect x="340" y="70" width="44" height="72" rx="5" fill="none" stroke="#FFFFFF" strokeWidth="2.5" strokeDasharray="6 5" />
          <rect x="340" y="52" width="34" height="17" rx="4" fill="#FFFFFF" />
          <text x="347" y="65" fontFamily="var(--font-space-mono), monospace" fontSize="12" fontWeight="700" fill="#0B1220">
            P2
          </text>
          <path
            d="M205 230Q290 -10 372 128"
            fill="none"
            stroke="#C8F03C"
            strokeWidth="4"
            strokeLinecap="round"
            strokeDasharray="2 11"
          />
          <circle cx="375" cy="132" r="6" fill="#FFFFFF" />
          <path
            d="M358 125V115H368M382 115H392V125M392 139V149H382M368 149H358V139"
            fill="none"
            stroke="#C8F03C"
            strokeWidth="4"
            strokeLinecap="round"
          />
          <rect x="398" y="104" width="124" height="22" rx="11" fill="#C8F03C" />
          <text x="406" y="120" fontFamily="var(--font-space-mono), monospace" fontSize="13" fontWeight="700" fill="#0B1220">
            shuttle · 0.97
          </text>
        </svg>
      </div>
    </div>
  );
}
