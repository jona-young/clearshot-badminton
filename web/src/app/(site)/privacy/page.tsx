import type { Metadata } from "next";

import { DraftNotice, PageHeader, Prose } from "@/components/site/PageHeader";
import { retention, site } from "@/content/site";

export const metadata: Metadata = {
  title: "Privacy policy · Clearshot",
  description: "What Clearshot collects, why, and how long it keeps it.",
};

// DRAFT outline only. Points come from docs/PLAN.md ("Legal and privacy", "Retention");
// a lawyer writes the real text. Canada's PIPEDA applies, plus GDPR if sold in Europe.
export default function PrivacyPage() {
  return (
    <>
      <PageHeader title="Privacy policy" />
      <div className="px-4">
        <DraftNotice>
          Draft outline, not in force. This policy has not been reviewed by a lawyer yet. The final version will
          replace this page before launch.
        </DraftNotice>
      </div>
      <Prose>
        <h2>What we collect</h2>
        <ul>
          <li>Your account details.</li>
          <li>The match videos you upload. These show the players on court.</li>
          <li>What we work out from a video: where the shuttle went and how each player moved.</li>
        </ul>

        <h2>Why we collect it</h2>
        <ul>
          <li>To make your 3D replay and stats.</li>
          <li>To let you share the replay with the other players and your coach.</li>
          <li>Only with your permission: to keep a few hard clips to train our system.</li>
        </ul>

        <h2>How long we keep it</h2>
        <ul>
          <li>
            Videos: {retention.freeVideoDays} days on the free plan, {retention.rawVideoDaysBase} days on base paid
            plans.
          </li>
          <li>Replay data: kept while you have an account, so you can see your progress over time.</li>
        </ul>

        <h2>People in your videos</h2>
        <p>
          Everyone on court must agree to be filmed. For anyone under 18, a parent or guardian must agree.
        </p>

        <h2>Deleting your data</h2>
        <p>
          You will be able to ask us to delete your account, your videos and your replays. How to do that will be
          described here before launch.
        </p>

        <h2>Where {site.name} is based</h2>
        <p>
          We are based in {site.basedIn} and follow Canadian privacy law (PIPEDA).
        </p>

        {/* TODO(lawyer): GDPR if selling in Europe, where data is stored, who we share it with, contact for privacy questions. */}
      </Prose>
    </>
  );
}
