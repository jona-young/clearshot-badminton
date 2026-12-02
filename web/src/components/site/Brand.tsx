import { cn } from "@/lib/utils";

/** The Volt highlighter stroke behind a word or two, as in the design's "broken down." */
export function Highlight({ children }: { children: React.ReactNode }) {
  return (
    <span className="relative inline-block">
      <span
        aria-hidden
        className="absolute top-[0.5em] -right-2 -left-1.5 h-[0.45em] -rotate-[1.5deg] rounded-[6px_14px_4px_12px/10px_4px_12px_6px] bg-volt"
      />
      <span className="relative">{children}</span>
    </span>
  );
}

/** Highlights the last word of a title. */
export function HighlightLast({ text }: { text: string }) {
  const cut = text.lastIndexOf(" ");
  if (cut < 0) return <Highlight>{text}</Highlight>;
  return (
    <>
      {text.slice(0, cut + 1)}
      <Highlight>{text.slice(cut + 1)}</Highlight>
    </>
  );
}

/** A short handwritten note in Permanent Marker, tilted like the design's "badminton, but with receipts". */
export function MarkerNote({ children, className }: { children: React.ReactNode; className?: string }) {
  return (
    <p className={cn("origin-left -rotate-2 font-marker text-[22px] leading-tight lowercase", className)}>{children}</p>
  );
}
