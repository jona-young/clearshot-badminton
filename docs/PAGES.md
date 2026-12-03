# Website pages

What each public page needs before launch, and where its facts come from.
Update this file in the same commit as any page change.

## How facts stay in step

- **One content file:** prices, contact email, retention days and FAQ answers live in
  `web/src/content/site.ts`. Pages read from it, so a change is made once.
- **Docs shown as-is:** the filming guide page reads `docs/FILMING.md` when the site is built.
  Edit the doc; the page follows.
- **Drafts are visible:** a yellow notice shows on any page whose content isn't final.
- **When `docs/PLAN.md` changes** pricing, retention or what v1 includes, update `site.ts` and
  tick the matching item below.

## Pages

| Page | Path | Status | Facts come from | Still needed |
| --- | --- | --- | --- | --- |
| Landing | `/` | Done, needs a real clip | `site.ts` (features, steps, setup numbers) | A real replay clip or screenshot instead of only the demo link |
| Pricing | `/pricing` | Draft | `site.ts` ← PLAN.md "Pricing strategy" | Final prices; sign-up buttons (now "Get in touch") once accounts exist |
| Filming guide | `/filming-guide` | Done | `docs/FILMING.md` | Photos of good and bad camera positions |
| FAQ | `/faq` | Done for decided answers | `site.ts` | Answers for the open questions below |
| About | `/about` | Draft | Page text | Founder story, photo |
| Contact | `/contact` | Waiting | `site.ts` `contactEmail` | The contact email address |
| Terms | `/terms` | Draft outline | PLAN.md "Legal and privacy" | Lawyer's text: liability, refunds, cancellation, governing law, training-consent wording |
| Privacy | `/privacy` | Draft outline | PLAN.md "Legal and privacy", "Retention" | Lawyer's text: GDPR, storage location, who data is shared with, delete-my-data steps |
| Results | `/results` | Prototype (BR09 data) | match JSON (`?src=`), video (`?video=` or Open video) | Uploader field in match JSON; how each rally ended; forehand/backhand; player positions for shots without a flight |

## Open questions (FAQ answers waiting on a decision)

- How long does processing take? (PLAN.md: "Processing time promise", not decided)
- What happens if a video can't be processed? (PLAN.md: "Failure UX", not decided)
- How long do higher plans keep video? (PLAN.md: "longer archives on higher tiers", no number yet)
- Do members of a paying club get Player access free or discounted? (PLAN.md: "Club perk")

## Pages not built yet

| Page | Needs first |
| --- | --- |
| Sign in | Supabase auth |
| My matches (uploads and their processing status) | Upload to R2 and the job queue |
| Credits (licenses of models and code we ship) | Final list from docs/LICENSES.md; PLAN.md asks for one |
