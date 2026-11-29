import { BlurFade } from "@/components/ui/blur-fade";

export function PageHeader({ title, intro }: { title: string; intro?: string }) {
  return (
    <BlurFade className="mx-auto max-w-3xl px-4 pt-16 pb-8 text-center">
      <h1 className="text-4xl font-extrabold tracking-tighter md:text-5xl">{title}</h1>
      {intro && <p className="mt-4 text-lg text-muted-foreground">{intro}</p>}
    </BlurFade>
  );
}

/** Shown on pages whose content isn't final, so nobody mistakes a draft for a promise. */
export function DraftNotice({ children }: { children: React.ReactNode }) {
  return (
    <div className="mx-auto mb-8 max-w-3xl rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm text-amber-900 dark:text-amber-200">
      {children}
    </div>
  );
}

/** Long-form text (terms, privacy, filming guide). */
export function Prose({ children }: { children: React.ReactNode }) {
  return (
    <div className="mx-auto max-w-3xl px-4 pb-20 [&_h2]:mt-10 [&_h2]:mb-3 [&_h2]:text-2xl [&_h2]:font-extrabold [&_h2]:tracking-tight [&_li]:mt-1 [&_p]:mt-3 [&_p]:text-muted-foreground [&_ul]:mt-3 [&_ul]:list-disc [&_ul]:pl-6 [&_ul]:text-muted-foreground [&_ol]:mt-3 [&_ol]:list-decimal [&_ol]:pl-6 [&_ol]:text-muted-foreground [&_strong]:text-foreground">
      {children}
    </div>
  );
}
