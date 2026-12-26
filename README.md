# cogniti0n.github.io

Personal homepage of Jungyoon Kim, built with [al-folio](https://github.com/alshedivat/al-folio) (v1.x; the theme itself lives in the `al_folio_*` gems).

## Where things are

| To change                      | Edit                                                     |
| ------------------------------ | -------------------------------------------------------- |
| Bio and photo                  | `_pages/about.md`, `assets/img/prof_pic.jpg`             |
| Publications                   | `_bibliography/papers.bib`                               |
| CV                             | `_data/cv.yml`                                           |
| Email and social links         | `_data/socials.yml`                                      |
| Co-author links, venue badges  | `_data/coauthors.yml`, `_data/venues.yml`                |
| Site title, features, metadata | `_config.yml`                                            |
| PDFs linked from posts         | `files/`                                                 |

**New blog post:** add `_posts/YYYY-MM-DD-name.md` with `title`, `date`, `description` and `tags`. Without a `permalink`, it is published at `/blog/YYYY/name/`.

**News on the front page:** add files to `_news/` and set `announcements.enabled: true` in `_pages/about.md`.

## Preview locally

With Docker, at <http://localhost:8080>:

```bash
docker compose up
```

Or with Ruby 3.2+ and ImageMagick, at <http://localhost:4000>:

```bash
bundle install
bundle exec jekyll serve
```

## Deployment

Pushing to `master` runs `.github/workflows/deploy.yml`, which builds the site and pushes it to the `gh-pages` branch. GitHub Pages must be set to deploy from `gh-pages` (Settings → Pages). Do not edit that branch by hand.

See the [al-folio customization guide](https://github.com/alshedivat/al-folio/blob/main/docs/CUSTOMIZE.md) for everything else.
