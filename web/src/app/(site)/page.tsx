import { ArrowRightIcon } from "lucide-react";
import Link from "next/link";

import { BlurFade } from "@/components/ui/blur-fade";
import { buttonVariants } from "@/components/ui/button";
import { Card, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { DotPattern } from "@/components/ui/dot-pattern";
import { NumberTicker } from "@/components/ui/number-ticker";
import { features, setupNumbers, site, steps } from "@/content/site";
import { cn } from "@/lib/utils";

// The brand's Volt highlighter stroke behind the end of the tagline (after its last comma).
function Tagline({ text }: { text: string }) {
  const cut = text.lastIndexOf(", ");
  if (cut < 0) return text;
  return (
    <>
      {text.slice(0, cut + 2)}
      <span className="relative inline-block">
        <span
          aria-hidden
          className="absolute top-[0.5em] -right-2 -left-1.5 h-[0.45em] -rotate-[1.5deg] rounded-[6px_14px_4px_12px/10px_4px_12px_6px] bg-volt"
        />
        <span className="relative">{text.slice(cut + 2)}</span>
      </span>
    </>
  );
}

export default function Home() {
  return (
    <>
      {/* Hero */}
      <section className="relative overflow-hidden">
        <DotPattern
          className={cn(
            "text-primary/25",
            "[mask-image:radial-gradient(520px_circle_at_center,white,transparent)]",
          )}
        />
        <div className="relative mx-auto flex max-w-4xl flex-col items-center px-4 py-24 text-center md:py-32">
          <BlurFade>
            <div className="rounded-full border-2 border-foreground bg-card px-4 py-1 font-mono text-xs font-bold uppercase tracking-wider">
              Singles and doubles · one phone · real club gyms
            </div>
          </BlurFade>
          <BlurFade delay={0.1}>
            <h1 className="mt-6 text-5xl font-extrabold tracking-tighter md:text-6xl">
              <Tagline text={site.tagline} />
            </h1>
          </BlurFade>
          <BlurFade delay={0.2}>
            <p className="mx-auto mt-6 max-w-2xl text-lg text-muted-foreground">{site.description}</p>
          </BlurFade>
          <BlurFade delay={0.3} className="mt-8 flex flex-wrap justify-center gap-3">
            <Link href="/replay" className={buttonVariants({ size: "lg" })}>
              Try the 3D demo <ArrowRightIcon data-icon="inline-end" />
            </Link>
            <Link href="/pricing" className={buttonVariants({ size: "lg", variant: "outline" })}>
              See pricing
            </Link>
          </BlurFade>
        </div>
      </section>

      {/* What you need */}
      <section className="border-y bg-muted/40">
        <div className="mx-auto grid max-w-5xl grid-cols-2 gap-6 px-4 py-10 text-center md:grid-cols-4">
          {setupNumbers.map((n) => (
            <div key={n.label}>
              <p className="font-mono text-3xl font-bold">
                <NumberTicker value={n.value} />
                {n.suffix}
              </p>
              <p className="mt-1 text-sm text-muted-foreground">{n.label}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Features */}
      <section className="mx-auto max-w-6xl px-4 py-20">
        <BlurFade inView>
          <h2 className="text-center text-3xl font-extrabold tracking-tighter">What you get</h2>
        </BlurFade>
        <div className="mt-10 grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {features.map((f, i) => (
            <BlurFade key={f.title} inView delay={0.05 * i}>
              <Card className="h-full">
                <CardHeader>
                  <CardTitle>{f.title}</CardTitle>
                  <CardDescription>{f.body}</CardDescription>
                </CardHeader>
              </Card>
            </BlurFade>
          ))}
        </div>
      </section>

      {/* How it works */}
      <section className="bg-muted/40">
        <div className="mx-auto max-w-5xl px-4 py-20">
          <BlurFade inView>
            <h2 className="text-center text-3xl font-extrabold tracking-tighter">How it works</h2>
          </BlurFade>
          <ol className="mt-10 grid gap-8 md:grid-cols-3">
            {steps.map((s, i) => (
              <BlurFade key={s.title} inView delay={0.1 * i}>
                <li className="text-center">
                  <span className="mx-auto flex size-10 items-center justify-center rounded-full border-2 border-foreground bg-volt font-mono font-bold text-foreground">
                    {i + 1}
                  </span>
                  <h3 className="mt-4 text-lg font-extrabold">{s.title}</h3>
                  <p className="mt-2 text-muted-foreground">{s.body}</p>
                </li>
              </BlurFade>
            ))}
          </ol>
          <p className="mt-10 text-center">
            <Link href="/filming-guide" className={buttonVariants({ variant: "link" })}>
              Read the filming guide <ArrowRightIcon data-icon="inline-end" />
            </Link>
          </p>
        </div>
      </section>

      {/* Clubs and players */}
      <section className="mx-auto grid max-w-5xl gap-4 px-4 py-20 md:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>For clubs and coaches</CardTitle>
            <CardDescription>
              One plan for the whole club, priced by hours of video. Every coach can use it, so there are no seats to
              count.
            </CardDescription>
          </CardHeader>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>For players</CardTitle>
            <CardDescription>
              Start free, pay per match, or pick a monthly plan if you play every week. In doubles, one upload gives all
              four players the replay.
            </CardDescription>
          </CardHeader>
        </Card>
      </section>

      {/* Call to action */}
      <section className="border-t">
        <div className="mx-auto flex max-w-3xl flex-col items-center px-4 py-20 text-center">
          <h2 className="text-3xl font-extrabold tracking-tighter">See a rally in 3D</h2>
          <p className="mt-3 text-muted-foreground">
            The demo plays a simulated match. Drag to walk around the court.
          </p>
          <Link href="/replay" className={buttonVariants({ size: "lg", className: "mt-6" })}>
            Open the demo <ArrowRightIcon data-icon="inline-end" />
          </Link>
        </div>
      </section>
    </>
  );
}
