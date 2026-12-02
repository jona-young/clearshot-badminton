import type { Metadata } from "next";
import Link from "next/link";

import { PageHeader } from "@/components/site/PageHeader";
import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from "@/components/ui/accordion";
import { faqs } from "@/content/site";

export const metadata: Metadata = {
  title: "FAQ · Clearshot",
  description: "Common questions about filming, replays, privacy and plans.",
};

export default function FaqPage() {
  return (
    <>
      <PageHeader title="Questions and answers" note="good questions" />
      <section className="page-wrap pb-20">
        <Accordion className="max-w-3xl gap-4">
          {faqs.map((f) => (
            <AccordionItem
              key={f.q}
              value={f.q}
              className="rounded-[16px] border-[3px] border-foreground bg-card px-5 shadow-[5px_5px_0_var(--foreground)] not-last:border-b-[3px]"
            >
              <AccordionTrigger className="py-4 text-lg font-extrabold hover:no-underline">{f.q}</AccordionTrigger>
              <AccordionContent className="pb-4 text-[15px] leading-[1.45] text-muted-foreground">{f.a}</AccordionContent>
            </AccordionItem>
          ))}
        </Accordion>
        <p className="mt-10 text-[17px] text-muted-foreground">
          Something else?{" "}
          <Link href="/contact" className="font-bold text-foreground underline decoration-volt decoration-[3px] underline-offset-4">
            Ask us
          </Link>
          .
        </p>
      </section>
    </>
  );
}
