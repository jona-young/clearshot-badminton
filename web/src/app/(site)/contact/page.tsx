import type { Metadata } from "next";

import { DraftNotice, PageHeader } from "@/components/site/PageHeader";
import { Card, CardContent } from "@/components/ui/card";
import { site } from "@/content/site";

import { ContactForm } from "./ContactForm";

export const metadata: Metadata = {
  title: "Contact · Clearshot",
  description: "Questions about plans, clubs or filming? Get in touch.",
};

export default function ContactPage() {
  return (
    <>
      <PageHeader
        title="Contact us"
        note="say hi"
        intro="Running a club, coaching, or just want to see your own game? Tell us what you need."
      />
      {site.contactEmail ? (
        <section className="page-wrap pb-20">
          <Card className="max-w-xl">
            <CardContent className="pt-2">
              <ContactForm to={site.contactEmail} />
              <p className="mt-6 text-sm text-muted-foreground">
                Or email us directly at{" "}
                <a href={`mailto:${site.contactEmail}`} className="font-bold text-foreground underline decoration-volt decoration-[3px] underline-offset-4">
                  {site.contactEmail}
                </a>
                .
              </p>
            </CardContent>
          </Card>
        </section>
      ) : (
        <div className="pb-20">
          <DraftNotice>The contact email isn&apos;t set up yet. It will appear here before launch.</DraftNotice>
        </div>
      )}
    </>
  );
}
