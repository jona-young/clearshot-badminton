import { readFileSync } from "node:fs";
import { join } from "node:path";

import type { Metadata } from "next";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import { PageHeader, Prose } from "@/components/site/PageHeader";

export const metadata: Metadata = {
  title: "Filming guide · Clearshot",
  description: "How to film a badminton match so Clearshot can turn it into a 3D replay.",
};

// docs/FILMING.md is the one copy of the guide; this page shows it as-is, read at build time.
// Its first line (the "# Filming guide (v0)" title) is replaced by the page header.
function loadGuide(): string {
  const md = readFileSync(join(process.cwd(), "..", "docs", "FILMING.md"), "utf8");
  return md.replace(/^# .*\n/, "");
}

export default function FilmingGuidePage() {
  return (
    <>
      <PageHeader title="Filming guide" note="get the shot right" intro="One phone, one court, one fixed position for the whole session." />
      <Prose>
        <div className="[&_table]:mt-4 [&_table]:w-full [&_table]:text-sm [&_td]:border-t [&_td]:py-2 [&_td]:pr-3 [&_td]:align-top [&_td]:text-muted-foreground [&_th]:py-2 [&_th]:pr-3 [&_th]:text-left [&_input]:mr-2 [&_ul:has(input)]:list-none [&_ul:has(input)]:pl-0">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{loadGuide()}</ReactMarkdown>
        </div>
      </Prose>
    </>
  );
}
