# ZilOps Labs Studio Site

Static studio landing page for [zilopslabs.com](https://zilopslabs.com).

This repository hosts only the public studio hub. It is intentionally separate from:

- `stergios-ziliaskopoulos/zilops-docs` (live Marketplace documentation for Audit Comment Exporter for Jira)
- `stergios-ziliaskopoulos/forge-audit-exporter` (private Atlassian Forge app repository)

## Files

- `index.html`: Semantic HTML5 landing page (Products, Upcoming, Contact)
- `styles.css`: Responsive stylesheet with automatic `prefers-color-scheme` light/dark theming
- `CNAME`: Custom domain configuration (`zilopslabs.com`) for GitHub Pages
- `.nojekyll`: Disables Jekyll processing on GitHub Pages
- `README.md`: This file

No frameworks, no build step, no external CDNs, and no tracking scripts.

## Local Preview

Open `index.html` directly in a browser or serve the folder locally:

```powershell
python -m http.server 8080
```

## Deployment

Deployed via GitHub Pages from branch `main`, root directory (`/`), with custom domain `zilopslabs.com`.
DNS and email forwarding are managed through Spaceship DNS and Spaceship Email Forwarding.

## Contact

- Support: `support@zilopslabs.com`
- Security: `security@zilopslabs.com`
