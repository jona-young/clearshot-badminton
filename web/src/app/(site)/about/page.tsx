import type { Metadata } from "next";

import { DraftNotice, PageHeader, Prose } from "@/components/site/PageHeader";
import { site } from "@/content/site";

export const metadata: Metadata = {
  title: "About · Clearshot",
  description: "Why Clearshot exists and who is behind it.",
};

export default function AboutPage() {
  return (
    <>
      <PageHeader title="About Clearshot" intro={site.tagline} />
      <div className="px-4">
        <DraftNotice>Draft: the founder story and team section still need to be written.</DraftNotice>
      </div>
      <Prose>
        <h2>Why we built it</h2>
        <p>
          Most club players never see their own game. Watching a phone video back is slow, and it is hard to judge how
          high a clear went or how fast a smash was from a flat picture.
        </p>
        <p>
          Clearshot takes the video you already film and rebuilds every rally in 3D. You can walk around the court,
          see the height, speed and landing spot of every shot, and see how each player moved.
        </p>

        <h2>Made for club badminton</h2>
        <p>
          It is built for the gyms people actually play in: busy halls, games on the next court, and doubles. It needs
          one phone and nothing on the players or rackets.
        </p>

        <h2>Where we are</h2>
        <p>We are based in {site.basedIn} and starting with local clubs and coaches.</p>

        {/* TODO(owner): founder story, photo, and who to talk to. */}
      </Prose>
    </>
  );
}
