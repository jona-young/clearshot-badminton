import type { Metadata } from "next";

import { DraftNotice, PageHeader, Prose } from "@/components/site/PageHeader";
import { retention, site } from "@/content/site";

export const metadata: Metadata = {
  title: "Terms of service · Clearshot",
  description: "The terms for using Clearshot.",
};

// DRAFT outline only. Every point comes from a decision in docs/PLAN.md; a lawyer writes the
// real text (docs/PLAN.md, "Legal and privacy").
export default function TermsPage() {
  return (
    <>
      <PageHeader title="Terms of service" />
      <div className="px-4">
        <DraftNotice>
          Draft outline, not in force. These terms have not been reviewed by a lawyer yet. The final version will
          replace this page before launch.
        </DraftNotice>
      </div>
      <Prose>
        <h2>What {site.name} does</h2>
        <p>
          You upload a video of a badminton match. We process it and give you a 3D replay with stats for each shot and
          each player.
        </p>

        <h2>Your videos</h2>
        <ul>
          <li>You must have permission from everyone who appears on court before you upload.</li>
          <li>For anyone under 18, a parent or guardian must give that permission.</li>
          <li>You keep ownership of your videos.</li>
        </ul>

        <h2>Using videos to improve {site.name}</h2>
        <p>
          With your permission, we may keep a small number of clips that our system found hard, to train it to do
          better. The exact wording of this permission is still being written.
        </p>

        <h2>How long we keep things</h2>
        <ul>
          <li>Free plan: the video is deleted after {retention.freeVideoDays} days.</li>
          <li>Base paid plans: the video is deleted after {retention.rawVideoDaysBase} days.</li>
          <li>The replay data (the 3D shuttle paths and player positions) is kept so you can track progress.</li>
        </ul>

        <h2>Plans and payment</h2>
        <ul>
          <li>Plans are sized in hours of video per month.</li>
          <li>Pay-per-match credits never expire.</li>
          <li>We don&apos;t block uploads if a club goes over its hours mid-season.</li>
        </ul>

        {/* TODO(lawyer): liability, refunds and cancellation, acceptable use, governing law, changes to terms. */}
      </Prose>
    </>
  );
}
