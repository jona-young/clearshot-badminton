import { ArrowRightIcon } from "lucide-react";
import Link from "next/link";

import { Highlight, MarkerNote } from "@/components/site/Brand";
import { CourtPicture } from "@/components/site/CourtPicture";
import { buttonVariants } from "@/components/ui/button";
import { Card, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { NumberTicker } from "@/components/ui/number-ticker";
import { features, setupNumbers, site, steps } from "@/content/site";

// Layout follows the landing page design in docs/brand/website/index.html.

function SectionTitle({ note, title }: { note: string; title: string }) {
  return (
    <div className="flex flex-col gap-3">
      <MarkerNote className="text-xl">{note}</MarkerNote>
      <h2 className="text-[36px] leading-[1.05] font-extrabold tracking-[-0.03em] md:text-[44px]">{title}</h2>
    </div>
  );
}

export default function Home() {
  return (
    <>
      {/* Hero */}
      <section className="page-wrap flex flex-wrap items-center gap-12 pt-8 pb-12 md:pt-14">
        <div className="flex min-w-0 flex-[1_1_420px] flex-col gap-[22px]">
          <MarkerNote>badminton, but with receipts</MarkerNote>
          <h1 className="text-[46px] leading-[1.02] font-extrabold tracking-[-0.04em] sm:text-[68px]">
            Every rally,
            <br />
            <Highlight>broken down.</Highlight>
          </h1>
          <p className="max-w-[500px] text-[19px] leading-normal text-muted-foreground">{site.description}</p>
          <div className="flex flex-wrap gap-3.5">
            <Link href="/replay" className={buttonVariants({ size: "lg" })}>
              Try the 3D demo
            </Link>
            <Link href="/pricing" className={buttonVariants({ size: "lg", variant: "outline" })}>
              See pricing
            </Link>
          </div>
        </div>
        <div className="min-w-0 flex-[1_1_480px]">
          <CourtPicture />
        </div>
      </section>

      {/* Features */}
      <section className="page-wrap pb-20">
        <div className="grid gap-5 md:grid-cols-2 lg:grid-cols-3">
          {features.map((f) => (
            <Card key={f.title} className="h-full">
              <CardHeader>
                <CardTitle>{f.title}</CardTitle>
                <CardDescription>{f.body}</CardDescription>
              </CardHeader>
            </Card>
          ))}
        </div>
      </section>

      {/* What you need */}
      <section className="page-wrap pb-20">
        <SectionTitle note="the whole kit" title="What you need" />
        <div className="mt-8 grid grid-cols-2 gap-5 md:grid-cols-4">
          {setupNumbers.map((n) => (
            <div key={n.label} className="rounded-[16px] border-[3px] border-foreground bg-card px-5 py-4">
              <p className="font-mono text-3xl font-bold">
                <NumberTicker value={n.value} decimalPlaces={"decimals" in n ? n.decimals : 0} />
                {n.suffix}
              </p>
              <p className="mt-1 text-[15px] text-muted-foreground">{n.label}</p>
            </div>
          ))}
        </div>
      </section>

      {/* How it works */}
      <section className="page-wrap pb-20">
        <SectionTitle note="three steps" title="How it works" />
        <ol className="mt-8 grid gap-5 md:grid-cols-3">
          {steps.map((s, i) => (
            <li key={s.title}>
              <Card className="h-full">
                <CardHeader>
                  <span className="flex size-10 items-center justify-center rounded-full border-[3px] border-foreground bg-volt font-mono font-bold">
                    {i + 1}
                  </span>
                  <CardTitle className="mt-3">{s.title}</CardTitle>
                  <CardDescription>{s.body}</CardDescription>
                </CardHeader>
              </Card>
            </li>
          ))}
        </ol>
        <p className="mt-8">
          <Link href="/filming-guide" className={buttonVariants({ size: "lg", variant: "outline" })}>
            Read the filming guide <ArrowRightIcon data-icon="inline-end" />
          </Link>
        </p>
      </section>

      {/* Clubs and players */}
      <section className="page-wrap pb-20">
        <SectionTitle note="who it's for" title="Clubs and players" />
        <div className="mt-8 grid gap-5 md:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle>For clubs and coaches</CardTitle>
              <CardDescription>
                One plan for the whole club, priced by hours of video. Every coach can use it, so there are no seats
                to count.
              </CardDescription>
            </CardHeader>
          </Card>
          <Card>
            <CardHeader>
              <CardTitle>For players</CardTitle>
              <CardDescription>
                Start free, pay per match, or pick a monthly plan if you play every week. In doubles, one upload gives
                all four players the replay.
              </CardDescription>
            </CardHeader>
          </Card>
        </div>
      </section>

      {/* Call to action */}
      <section className="page-wrap pb-24">
        <div className="flex flex-col items-start gap-5 rounded-[22px] border-[3px] border-foreground bg-volt px-6 py-10 shadow-[8px_8px_0_var(--foreground)] md:flex-row md:items-center md:justify-between md:px-10">
          <div>
            <h2 className="text-[32px] leading-tight font-extrabold tracking-[-0.03em] md:text-[40px]">
              See a rally in 3D
            </h2>
            <p className="mt-2 text-[17px]">The demo plays a simulated match. Drag to walk around the court.</p>
          </div>
          <Link href="/replay" className={buttonVariants({ size: "lg", className: "shadow-[4px_4px_0_#fff]" })}>
            Open the demo <ArrowRightIcon data-icon="inline-end" />
          </Link>
        </div>
      </section>
    </>
  );
}
