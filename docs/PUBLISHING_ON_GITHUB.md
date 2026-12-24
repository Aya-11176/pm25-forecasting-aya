# Publishing this repository on GitHub (GitHub Desktop route)

1. **Unzip** the project to a folder you control, e.g. `Documents/pm25-gradient-boosting`.
2. Put the course CSV at `data/raw/shared_cleaned_dataset.csv` (so you can run it locally). It is listed in `.gitignore`, so Git will not upload it.
3. Open **GitHub Desktop** -> *File -> Add local repository...* -> choose the folder. If it says "not a Git repository", click **create a repository here**.
4. In the left panel you will see all files. Check that `data/raw/shared_cleaned_dataset.csv` and `logs/` are **not** listed.
5. Summary box: `Initial commit: PM2.5 forecasting with Gradient Boosting` -> **Commit to main**.
6. **Publish repository**. Name: `pm25-gradient-boosting-forecasting`. Description: `Leakage-safe daily PM2.5 forecasting with Gradient Boosting: temporal/spatial validation, ablation, statistics, explainability`. Tick **Keep this code private** until you have confirmed the dataset licence and your teacher agrees; you can make it public later (GitHub -> Settings -> Danger zone -> Change visibility).
7. On github.com open the repo: README renders automatically; the notebooks render with their outputs and figures.
8. Add *Topics*: `machine-learning`, `time-series`, `gradient-boosting`, `air-quality`, `data-leakage`, `scikit-learn`.

Command-line alternative:
```bash
cd pm25-gradient-boosting
git init && git add . && git commit -m "Initial commit: PM2.5 forecasting with Gradient Boosting"
git branch -M main
git remote add origin https://github.com/<your-username>/pm25-gradient-boosting-forecasting.git
git push -u origin main
```

Later changes: edit -> GitHub Desktop shows the diff -> write a short message -> Commit -> Push origin.

Before making it public: replace `G7` with your official group id folder name (`results/BXX-YY/`), put the real author names (or leave them out) in the README, and keep personal data out of commit messages.
