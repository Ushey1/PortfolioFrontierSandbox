FRONTIER SANDBOX (CSCI x170 final project, Track D, D-2.0-05)
Asher Oortman, solo

Question: does capping each stock at 25% make the max Sharpe portfolio lose less Sharpe out of
sample than the plain long only frontier, at 60, 120 and 252 day estimation windows?

INSTALL (Python 3.12+)
    pip install numpy pandas scipy matplotlib pytest
    pip install yfinance            (only needed to re-download the data)

All commands below run from the project folder (the one that contains code/ and data/).

RUN, IN ORDER
1. Data (already included in data/; this step only rebuilds it)
       python code/download_data.py
   Downloads daily adjusted closes from Yahoo Finance, 2015-01-02 to 2025-12-31, drops any date
   with a missing ticker, and writes data/prices.csv (10 stocks + SPY) and data/prices_heldout.csv
   (8 held out stocks). Prints the row counts (2766 each) and the first rows.

2. Correctness checks (about 20 seconds, 22 tests)
       python -m pytest code/tests -q
   Closed form minimum variance match, Merton's analytic frontier, a 3 asset hand computation,
   the synthetic known case, direct return calculations, weight rules, a look ahead check, a
   sanity test for every study, data and download function, and a sandbox smoke test that
   drives every control. (Without pytest: python code/tests/test_frontier.py, and the same for
   test_study.py and test_sandbox.py)

3. Walk forward study (about 30 seconds)
       python code/study.py
   Writes code/output/quarters.csv, summary.csv, verdict.csv, robustness.csv and
   report/figures/fig1..fig3. Prints the hypothesis check, the robustness checks and the summary.

4. The teaching tool (opens a window)
       python code/sandbox.py
   Weight sliders, lookback buttons, estimation date slider, click a frontier point for its
   weights, Reveal next quarter, Scenario 1/2/3, Reset.

5. Answer key numbers for the classroom activity
       python code/answer_key.py          -> teaching/answer_key_numbers.txt

NO DOWNLOAD? Add --data sample to steps 3, 4 and 5 to use the seeded synthetic market
(10 stocks plus a market factor, known mean and covariance). Outputs get a _sample suffix.

FILES
    code/frontier.py       frontier engine (handwritten on scipy.optimize): long only, capped,
                           unconstrained; min variance, max Sharpe, target return, closed forms
    code/synthetic.py      seeded one factor market with a known mean and covariance
    code/data.py           loads data/ (or the synthetic sample) as daily returns
    code/study.py          walk forward evaluator, costs, baselines, hypothesis and robustness checks
    code/figures.py        the three report figures
    code/sandbox.py        the interactive teaching tool
    code/answer_key.py     numbers for the activity's answer key
    code/tests/            correctness, sanity and smoke tests
    code/output/           CSV results written by study.py
    report/                FEP_report.pdf, FEP_slides.pdf, FEP_video_link.txt, figures/
    teaching/              activity.pdf (3 questions + answer key), instructor_guide.pdf,
                           answer_key_numbers.txt
    rubric/                FEP_rubric.pdf (proposed rubric, evidence, changes, self assessment)

METHOD IN ONE PARAGRAPH
Build period 2015 to 2020, test period 2021 to 2025 (not used until the tool was frozen). At the
first trading day of each quarter (20 rebalances), each rule estimates mean and covariance on the
previous 60, 120 or 252 trading days, picks the max Sharpe and min variance weights, and holds
them (drifting, buy and hold) for the quarter. Costs are 10 bps of turnover at each rebalance.
Sharpe uses rf = 0. Sharpe gap = in sample Sharpe minus the realized Sharpe of that quarter.
Baselines: equal weights (rebalanced quarterly, same costs) and SPY buy and hold.
