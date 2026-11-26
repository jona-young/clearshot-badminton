import { CheckIcon } from "lucide-react";
import type { Metadata } from "next";
import Link from "next/link";

import { DraftNotice, PageHeader } from "@/components/site/PageHeader";
import { BorderBeam } from "@/components/ui/border-beam";
import { buttonVariants } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card";
import { clubTiers, currency, playerTiers, pricingIsDraft, pricingNotes, type Tier } from "@/content/site";

export const metadata: Metadata = {
  title: "Pricing · Clearshot",
  description: "Plans for players and clubs, priced by hours of video.",
};

function TierCard({ tier }: { tier: Tier }) {
  return (
    <Card className="relative h-full overflow-hidden">
      {tier.highlight && <BorderBeam size={120} duration={8} />}
      <CardHeader>
        <CardTitle>{tier.name}</CardTitle>
        <CardDescription>{tier.for}</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-1 flex-col gap-4">
        <div>
          <span className="text-4xl font-semibold tracking-tight">{tier.price}</span>
          {tier.period && <span className="ml-1 text-sm text-muted-foreground">{tier.period}</span>}
          {tier.yearly && <p className="text-sm text-muted-foreground">{tier.yearly}</p>}
        </div>
        <ul className="flex flex-col gap-2 text-sm">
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
        intro="Plans are sized in hours of video, because that is what it costs us to process. Start free and move up when you need to."
      />
      {pricingIsDraft && (
        <div className="px-4">
          <DraftNotice>
            These prices are a draft and may change before launch. All prices in {currency}.
          </DraftNotice>
        </div>
      )}

      <section className="mx-auto max-w-6xl px-4">
        <h2 className="text-2xl font-semibold tracking-tight">For players</h2>
        <div className="mt-6 grid gap-4 md:grid-cols-2 lg:grid-cols-4">
          {playerTiers.map((t) => (
            <TierCard key={t.name} tier={t} />
          ))}
        </div>
      </section>

      <section className="mx-auto mt-16 max-w-6xl px-4">
        <h2 className="text-2xl font-semibold tracking-tight">For clubs and coaches</h2>
        <div className="mt-6 grid gap-4 md:grid-cols-3">
          {clubTiers.map((t) => (
            <TierCard key={t.name} tier={t} />
          ))}
        </div>
      </section>

      <section className="mx-auto mt-16 max-w-3xl px-4 pb-20">
        <ul className="flex flex-col gap-2 text-sm text-muted-foreground">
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
