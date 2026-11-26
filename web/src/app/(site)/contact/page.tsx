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
        intro="Running a club, coaching, or just want to see your own game? Tell us what you need."
      />
      <section className="mx-auto max-w-xl px-4 pb-20">
        {site.contactEmail ? (
          <Card>
            <CardContent className="pt-2">
              <ContactForm to={site.contactEmail} />
              <p className="mt-6 text-sm text-muted-foreground">
                Or email us directly at{" "}
                <a href={`mailto:${site.contactEmail}`} className="text-primary underline-offset-4 hover:underline">
                  {site.contactEmail}
                </a>
                .
              </p>
            </CardContent>
          </Card>
        ) : (
          <DraftNotice>The contact email isn&apos;t set up yet. It will appear here before launch.</DraftNotice>
        )}
      </section>
    </>
  );
}
