import { CheckIcon } from "lucide-react";
import type { Metadata } from "next";
import Link from "next/link";

import { DraftNotice, PageHeader } from "@/components/site/PageHeader";
import { buttonVariants } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import { clubTiers, currency, playerTiers, pricingIsDraft, pricingNotes, type Tier } from "@/content/site";

export const metadata: Metadata = {
  title: "Pricing · Clearshot",
  description: "Plans for players and clubs, priced by hours of video.",
};

function TierCard({ tier }: { tier: Tier }) {
  return (
    <Card className={cn("relative h-full overflow-hidden", tier.highlight && "bg-[#F6FBE3] shadow-[6px_6px_0_var(--volt)]")}>
      {tier.highlight && (
        <span className="absolute top-4 right-4 rotate-3 font-marker text-sm lowercase">most picked</span>
      )}
      <CardHeader>
        <CardTitle>{tier.name}</CardTitle>
        <CardDescription>{tier.for}</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-1 flex-col gap-4">
        <div>
          <span className="font-mono text-4xl font-bold tracking-tight">{tier.price}</span>
          {tier.period && <span className="ml-1 text-sm text-muted-foreground">{tier.period}</span>}
          {tier.yearly && <p className="text-sm text-muted-foreground">{tier.yearly}</p>}
        </div>
        <ul className="flex flex-col gap-2 text-[15px]">
          {[tier.videoHours, tier.matches, ...tier.includes].map((line) => (
            <li key={line} className="flex gap-2">
              <CheckIcon className="mt-0.5 size-4 shrink-0 text-primary" />
              {line}
            </li>
          ))}
        </ul>
      </CardContent>
      <CardFooter>
        {/* Sign-up doesn't exist yet: send people to the contact page for now. */}
        <Link
          href="/contact"
          className={buttonVariants({ variant: tier.highlight ? "default" : "outline", className: "w-full" })}
        >
          Get in touch
        </Link>
      </CardFooter>
    </Card>
  );
}

export default function PricingPage() {
  return (
    <>
      <PageHeader
        title="Pricing"
        note="start free"
        intro="Plans are sized in hours of video, because that is what it costs us to process. Start free and move up when you need to."
      />
      {pricingIsDraft && (
        <DraftNotice>These prices are a draft and may change before launch. All prices in {currency}.</DraftNotice>
      )}

      <section className="page-wrap">
        <h2 className="text-[28px] font-extrabold tracking-[-0.02em]">For players</h2>
        <div className="mt-6 grid gap-4 md:grid-cols-2 lg:grid-cols-4">
          {playerTiers.map((t) => (
            <TierCard key={t.name} tier={t} />
          ))}
        </div>
      </section>

      <section className="page-wrap mt-16">
        <h2 className="text-[28px] font-extrabold tracking-[-0.02em]">For clubs and coaches</h2>
        <div className="mt-6 grid gap-4 md:grid-cols-3">
          {clubTiers.map((t) => (
            <TierCard key={t.name} tier={t} />
          ))}
        </div>
      </section>

      <section className="page-wrap mt-16 pb-20">
        <ul className="flex max-w-3xl flex-col gap-2 text-[15px] text-muted-foreground">
          {pricingNotes.map((n) => (
            <li key={n} className="flex gap-2">
              <CheckIcon className="mt-0.5 size-4 shrink-0 text-primary" />
              {n}
            </li>
          ))}
        </ul>
      </section>
    </>
  );
}
