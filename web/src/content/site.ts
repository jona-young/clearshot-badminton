// Every fact the public pages show lives here, so a change is made once.
// Where a fact comes from is noted next to it. docs/PAGES.md lists what is still missing.
// `null` means "not decided yet": the pages show a placeholder instead of guessing.

export const site = {
  name: "Clearshot",
  tagline: "Your badminton match, replayed in 3D.",
  description:
    "Film a match with one phone. Clearshot turns it into a 3D replay with shuttle height, speed and landing spots for every shot.",
  // TODO(owner): pick the address before launch.
  contactEmail: null as string | null,
  // docs/PLAN.md, "Market": start local.
  basedIn: "Toronto, Canada",
};

export const nav = [
  { href: "/pricing", label: "Pricing" },
  { href: "/filming-guide", label: "Filming guide" },
  { href: "/faq", label: "FAQ" },
  { href: "/about", label: "About" },
] as const;

export const footerLinks = [
  { href: "/contact", label: "Contact" },
  { href: "/terms", label: "Terms" },
  { href: "/privacy", label: "Privacy" },
] as const;

// docs/PLAN.md, "Overview" (v1 output) and "Edge over existing apps".
export const features = [
  {
    title: "A true 3D replay",
    body: "Walk around the court and watch every rally from behind, from the side or from above. Most apps only show a flat 2D picture.",
  },
  {
    title: "Height, speed and landing for every shot",
    body: "See how high each shot went, how fast it left the racket, and where it landed, in or out.",
  },
  {
    title: "Footwork trails and heatmaps",
    body: "See where each player moved and which parts of the court they covered.",
  },
  {
    title: "Built for real club gyms",
    body: "Busy halls with games on the next court are expected, not a problem.",
  },
  {
    title: "Singles and doubles",
    body: "Doubles is where most club players play, so it is supported from the start.",
  },
  {
    title: "One phone, nothing to wear",
    body: "No sensors on rackets or players. A phone on a normal tripod is all you need.",
  },
] as const;

export const steps = [
  { title: "Film", body: "Put a phone on a normal tripod, back and off one corner of the court, and record the match." },
  { title: "Upload", body: "Upload the video from your browser." },
  { title: "Watch", body: "Open the 3D replay and share the link with your partner, opponents or coach." },
] as const;

// docs/FILMING.md, shown as quick numbers on the landing page.
export const setupNumbers = [
  { value: 1, suffix: " phone", label: "on a tripod" },
  { value: 1.5, decimals: 1, suffix: " m", label: "lens height, from a corner" },
  { value: 60, suffix: " fps", label: "frame rate, at 1080p" },
  { value: 4, suffix: " corners", label: "of the court in frame" },
] as const;

// docs/PLAN.md, "Pricing strategy". DRAFT: the table is still being changed there.
// Keep this in step with PLAN.md; `pricingIsDraft` shows a notice on the page.
export const pricingIsDraft = true;
export const currency = "USD";

export type Tier = {
  name: string;
  price: string;
  period?: string;
  yearly?: string;
  for: string;
  videoHours: string;
  matches: string;
  includes: string[];
  highlight?: boolean;
};

export const playerTiers: Tier[] = [
  {
    name: "Free",
    price: "$0",
    for: "Curious players",
    videoHours: "About 0.4 hours a month",
    matches: "2 matches a month",
    includes: ["3D replay", "Video kept 7 days", "Share links carry a watermark"],
  },
  {
    name: "Pay per match",
    price: "$1.90",
    period: "per match",
    yearly: "or 5 for $6.25",
    for: "Occasional players",
    videoHours: "Up to 15 minutes per match",
    matches: "Buy only what you use",
    includes: ["Full replay", "Video kept 30 days", "Credits never expire"],
  },
  {
    name: "Player",
    price: "$16",
    period: "per month",
    yearly: "or $160 a year",
    for: "Regular players, 1–2 sessions a week",
    videoHours: "4 hours a month",
    matches: "About 20 matches a month",
    includes: ["Full stats", "Progress over time"],
    highlight: true,
  },
  {
    name: "Heavy Player",
    price: "$40",
    period: "per month",
    yearly: "or $400 a year",
    for: "Players who film most sessions, 3+ a week",
    videoHours: "10 hours a month",
    matches: "About 50 matches a month",
    includes: ["Full stats", "Progress over time"],
  },
];

export const clubTiers: Tier[] = [
  {
    name: "Club Small",
    price: "$80",
    period: "per month",
    for: "Small clubs",
    videoHours: "20 hours a month",
    matches: "About 100 matches a month",
    includes: ["Unlimited coaches"],
  },
  {
    name: "Club Medium",
    price: "$240",
    period: "per month",
    for: "Mid-size clubs",
    videoHours: "60 hours a month",
    matches: "About 300 matches a month",
    includes: ["Unlimited coaches"],
    highlight: true,
  },
  {
    name: "Club Large",
    price: "$595",
    period: "per month",
    for: "Academies and large clubs",
    videoHours: "150 hours a month",
    matches: "About 750 matches a month",
    includes: ["Unlimited coaches"],
  },
];

export const pricingNotes = [
  "Match counts assume 12-minute matches.",
  "Clubs pay by video hours, not by coach, so every coach at the club can use it.",
  "Over your hours? Extra hours are about $4 each, or you can upgrade. Uploads are never blocked mid-season.",
  "In doubles, one person uploads and all four players get the replay.",
];

// docs/PLAN.md, "Retention".
export const retention = {
  rawVideoDaysBase: 30,
  freeVideoDays: 7,
};

// Only questions whose answers are decided. Open ones are listed in docs/PAGES.md.
export const faqs = [
  {
    q: "What do I need to film a match?",
    a: "One phone and a normal tripod, with the lens about 1.5 m off the floor. Put it back and off one corner of the court so all four corners of the court are in the picture. The filming guide has the details.",
  },
  {
    q: "Does it work in a busy gym with other games going on?",
    a: "Yes. Club halls with games on the next court are what Clearshot is built for. Framing your court tightly helps.",
  },
  {
    q: "Does it work for doubles?",
    a: "Yes, singles and doubles are both supported.",
  },
  {
    q: "Who can see my replay?",
    a: "In doubles, one person uploads and all four players get the replay. You can also share the link with a coach.",
  },
  {
    q: "How long do you keep my video?",
    a: "The video is deleted after 7 days on the free plan and 30 days on the base paid plans. Higher plans may keep it longer. The 3D replay data, which is small, is kept so you can still see your progress over time.",
  },
  {
    q: "Does it tell me what kind of shot I played, like a smash or a drop?",
    a: "Not yet. The first version shows height, speed and landing spot for every shot, but doesn't name the shot type.",
  },
  {
    q: "Does it work live, during the match?",
    a: "No. You upload the video after the match and the replay is ready once processing is done.",
  },
  {
    q: "Can I use more than one camera?",
    a: "Not yet. Clearshot works from one fixed phone.",
  },
  {
    q: "Is there an app?",
    a: "Not yet. You upload from the website, and your phone's normal camera app records well enough.",
  },
  {
    q: "Do the people in the video need to agree to be filmed?",
    a: "Yes. Everyone on court should agree before you film. For anyone under 18, a parent or guardian must agree.",
  },
] as const;
