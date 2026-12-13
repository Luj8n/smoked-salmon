# AI metadata review

Optional review for `salmon up`, `salmon tag` and their web jobs. Checks album metadata and release type against release pages.
Does not inspect audio or edit individual track titles or filenames. Disabled by default.

Salmon trims whitespace around record labels when it reads tags, parses stores and applies edits.
It keeps internal spacing. A blank label counts as missing. This also runs with AI review disabled.

The reviewer receives the original album tags and a separate record from each selected store.
Each record includes the store’s track titles, disc and track numbers, ISRCs when available, and artist
credits before merging. Salmon distinguishes roles stated by the store from roles it inferred, including
Tidal’s main and guest roles. These track details are read-only and exclude local filenames and paths.
Salmon shares a 48,000-character allowance for track details equally across selected records and reports
how many tracks it omitted from each partial list.

If iTunes finds no albums for a query, salmon also searches the Apple Music catalog once per storefront
that answered. This fallback works with AI review disabled.

Salmon treats numbered DistroKid labels such as `3624970 Records DK` as placeholders.
It uses a named imprint from a selected store when available and otherwise uses `Self-Released`.
The reviewer cannot put the placeholder back.

Salmon identifies film scores before AI review and keeps explicit per-track composers on soundtracks.
A performer can also be the composer. An album-level credit alone never adds a composer to every track.
Deezer’s `Films/Games` category maps to `Soundtracks`. When another store identifies a film score,
secondary styles from an Apple Music soundtrack need support from the files or another source to
enter the merged genres. The reviewer can still see Apple’s classification.

Salmon checks the album byline separately from the track credits, even with AI review off.
On a non-classical album, if the available store bylines agree on one artist and only that artist
leads every track, rotating co-leads appear once as guests on the album. They keep their individual
track roles. This also keeps a large number of collaborators from triggering the compilation heuristic.
Joint, conflicting and various-artist bylines keep the usual track-based credits.

With web search enabled, salmon gives the reviewer full album links supplied by Qobuz and Apple Music
when the store and album ID match the selection. These links come from the existing lookup and stay out
of the upload. If the selected link is a player or redirect and no full link is available, the reviewer
searches the store by artist and title and checks the album ID before using a regional listing.
The reviewer identifies selected store records by number, separately from web citations.
Salmon labels these references `[Salmon lookup]` using the selected record’s own title and URL.
An unopened citation matching a selected record shows that a lookup was available and that no
visit was recorded. Its claims cannot satisfy checks that require an opened page.

A citation marked `[no recorded page visit]` has no matching visit in the provider's log. Opening another
regional listing or a short link for the same album does not verify the cited URL.
When a citation is unmatched, the Codex web log reports searches, page actions and distinct page URLs.
It lists recorded URLs that did not match any citation so you can compare regions, paths and track IDs.
Diagnostics hide query values except for numeric identifiers.
A search result counts only if a later completed open or find action points to its URL or an unambiguous
reference in the event log. A recorded action alone cannot establish what the page said.

When artist bylines differ in capitalization, the reviewer sees which spelling came from each store
and the file tags. It can check the artist’s own release credit and the supplied store links. A suggested
case change needs that exact spelling in a selected store’s artist credits or in an artist citation
from a page the reviewer opened. Applying it carries the spelling to matching track credits.

The review lists each changed artist separately. Changes to album roles leave track roles intact.
An addition or role change needs a matching main credit on a selected album byline or an opened citation
naming that artist and role. Removing an artist needs an opened citation identifying the credit as erroneous.
Salmon flags possible aliases for manual review and keeps the original credit. When checks reject some
suggestions, the original explanation appears separately from the changes still on offer.

Release types use RED's categories for both RED and OPS; the review explains its choice.
Genre additions and removals each need a citation from an opened page naming the genre in question.
Salmon keeps existing genres when a source only lists a different genre. It flags likely spelling mistakes for review.

## Use Codex with your ChatGPT plan

Install a recent [Codex CLI](https://developers.openai.com/codex/cli), then run `codex login` and sign in with
ChatGPT. Codex must be on salmon's `PATH` and logged in as the user running salmon.

Add to `config.toml`:

```toml
[upload.ai_review]
enabled = true
provider = "codex"
codex_model = "gpt-6.1-sol"
reasoning_effort = "high"
use_web_search = true
timeout_seconds = 300
```

No API key needed. Your Codex subscription limits apply. Start with high reasoning; use medium for faster reviews.
Each review runs in a temporary, read-only session with shell and plugins disabled. Your Codex settings are ignored;
its saved login is reused. API users can keep their existing settings: `provider` defaults to `"openai"`.

## Review flow

Manual review → AI suggestions → apply or keep original → manual review after applying.
You can also give the model instructions and rerun. Codex reruns start a fresh session.

- `--skip-initial-review`: AI first.
- `--apply-ai-suggestions` or `-yyy`: automatically run and apply AI suggestions.

If AI review fails, salmon falls back to normal metadata review. All settings are in
[config.reference.toml](../src/salmon/data/config.reference.toml).
