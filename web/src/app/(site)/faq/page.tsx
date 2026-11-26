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
      <PageHeader title="Questions and answers" />
      <section className="mx-auto max-w-3xl px-4 pb-20">
        <Accordion>
          {faqs.map((f) => (
            <AccordionItem key={f.q} value={f.q}>
              <AccordionTrigger className="text-base">{f.q}</AccordionTrigger>
              <AccordionContent className="text-muted-foreground">{f.a}</AccordionContent>
            </AccordionItem>
          ))}
        </Accordion>
        <p className="mt-10 text-center text-muted-foreground">
          Something else?{" "}
          <Link href="/contact" className="text-primary underline-offset-4 hover:underline">
            Ask us
          </Link>
          .
        </p>
      </section>
    </>
  );
}
