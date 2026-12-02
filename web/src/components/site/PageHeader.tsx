import { HighlightLast, MarkerNote } from "./Brand";

// Inner pages follow the landing page hero: handwritten note, big left-aligned title with the
// Volt highlighter on its last word, then a short intro.
export function PageHeader({ title, intro, note }: { title: string; intro?: string; note?: string }) {
  return (
    <div className="page-wrap flex flex-col gap-5 pt-10 pb-10 md:pt-14">
      {note && <MarkerNote>{note}</MarkerNote>}
      <h1 className="text-[44px] leading-[1.02] font-extrabold tracking-[-0.04em] md:text-[60px]">
        <HighlightLast text={title} />
      </h1>
      {intro && <p className="max-w-[560px] text-[19px] leading-normal text-muted-foreground">{intro}</p>}
    </div>
  );
}

/** Shown on pages whose content isn't final, so nobody mistakes a draft for a promise. */
export function DraftNotice({ children }: { children: React.ReactNode }) {
  return (
    <div className="page-wrap mb-10">
      <div className="max-w-3xl rounded-[16px] border-[3px] border-dashed border-foreground bg-volt/30 px-5 py-3 text-[15px]">
        {children}
      </div>
    </div>
  );
}

/** Long-form text (terms, privacy, filming guide). */
export function Prose({ children }: { children: React.ReactNode }) {
  return (
    <div className="page-wrap pb-20">
      <div className="max-w-3xl text-[17px] leading-relaxed [&_h2]:mt-12 [&_h2]:mb-3 [&_h2]:text-[28px] [&_h2]:leading-tight [&_h2]:font-extrabold [&_h2]:tracking-[-0.02em] [&_h3]:mt-8 [&_h3]:text-xl [&_h3]:font-extrabold [&_li]:mt-1 [&_p]:mt-3 [&_p]:text-muted-foreground [&_ul]:mt-3 [&_ul]:list-disc [&_ul]:pl-6 [&_ul]:text-muted-foreground [&_ol]:mt-3 [&_ol]:list-decimal [&_ol]:pl-6 [&_ol]:text-muted-foreground [&_strong]:text-foreground [&_a]:font-bold [&_a]:text-foreground [&_a]:underline [&_a]:decoration-volt [&_a]:decoration-[3px] [&_a]:underline-offset-4">
        {children}
      </div>
    </div>
  );
}
