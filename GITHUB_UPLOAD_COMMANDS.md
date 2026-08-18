# GitHub upload commands

## 1. Create the empty repository

On GitHub, sign in to the `Open-Science-Lab1` account and create a new public
repository named:

`nemad-chemical-domain-reliability`

Do not add a GitHub-generated README, licence, or `.gitignore`; these files are
already included in the prepared project.

## 2. Review the two administrative placeholders

Before the public push:

1. Select the intended software licence and replace the temporary `LICENSE`
   notice if open-source reuse is desired.
2. Complete `CITATION.cff.template`, rename it to `CITATION.cff`, and insert the
   final authors, repository URL, release date, and Zenodo DOI when available.

## 3. Upload from Ubuntu Terminal

Open Terminal inside the extracted project folder and run:

```bash
git init
git branch -M main
git add .
git status
git commit -m "Initial public reproducibility release"
git remote add origin https://github.com/Open-Science-Lab1/nemad-chemical-domain-reliability.git
git push -u origin main
```

If Git asks for author identity, configure it before the commit:

```bash
git config user.name "YOUR NAME"
git config user.email "YOUR GITHUB EMAIL"
```

For HTTPS authentication, use GitHub's browser/device authorization or a
personal access token; an account password is not accepted for Git pushes.

## 4. Verify after pushing

Check that:

- the GitHub Actions test workflow completes successfully;
- `data/raw/`, `.venv/`, `outputs/`, and large archives were not committed;
- the README renders correctly;
- the repository About section links to the article or Zenodo DOI when ready.
