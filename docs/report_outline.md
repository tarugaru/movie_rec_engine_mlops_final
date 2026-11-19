# Final report outline

Rubric: each of the eight graded areas is worth 5 points. Owners are in brackets; each member writes their own
section. The assignment requires an explicit statement of who did what; the contribution table (section 9) covers it.

1. **Problem statement and system architecture** [all, Ellie assembles]: MovieLens 1M, predict ratings and top-10
   lists; architecture diagram (Airflow, Optuna, MLflow registry, FastAPI container, Evidently monitoring).
2. **Data ingestion and baselines** [Tallulah]: per-user chronological 80/10/10 split, hash manifest, why RMSE and
   NDCG@10, baseline scores, test isolation.
3. **Pipeline automation and experiment tracking** [Anisa]: training DAG, Optuna trials in MLflow, v1.0.0 and the
   `production` alias.
4. **Containerization and deployment** [Noah]: Docker image, endpoints, validation, fallback, request log, API tests.
5. **Monitoring and baseline** [Ellie]: what is monitored and why (monitoring_plan.md section 1), the Evidently
   wrapper, thresholds and the natural-drift noise floor, the clean-batch result (no alert).
6. **Drift engineering and verification** [Ellie]: scenario table; for each scenario a before/after screenshot, what
   fired, what correctly did not fire; data drift vs concept drift; the two alert layers (API 422 and Evidently).
7. **GitHub usage and repository structure** [Anisa with all]: branches, PRs, commit history, README run order, tests.
8. **Challenges and future work** [all]: e.g. models beat the popularity baseline on RMSE but not on NDCG@10; labels
   arrive late so quality drift lags data drift; thresholds tuned on one dataset; next steps (automatic retraining
   trigger, per-segment monitoring, alert routing).
9. **Contributions** [all]: table of member, areas owned, deliverables, PR links.

Slide deck follows the assignment's order: problem and EDA, metric, architecture, tracking, deployment and monitoring, drift analysis, repository link. Backup demo video recorded Dec 6.
