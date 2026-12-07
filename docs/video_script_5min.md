# YouTube video script: 5 minutes, the model + web app tour

About 720 spoken words, which is just under 5 minutes at a normal pace. **Say** lines are read as written.
**Do** lines are what to show while saying them. Each part of the model is explained on the page where you
can see it working.

## Before recording

1. Start the site: `.\scripts\run_app.ps1`, then open http://127.0.0.1:5050.
2. Browser full screen, zoom 110-125%, other tabs closed, notifications off.
3. Delete any old "League 1 Demo" on the Leagues page.
4. Know 6-8 players on your real team to type into My lineup.
5. Optional: have your activity diagram (or the pipeline slide) open for the 0:20 part.
6. Record with `Win+Alt+R` (Xbox Game Bar), mic on.

---

## 0:00 Intro (20 s)

**Do:** Home page.

**Say:** "Hi, I'm Lucas Brown, and this is Who Should I Draft. The web app is called Front Office. It's an
AI fantasy football assistant for the two big decisions: who to draft before the season, and who to start
each week. I'll walk through how the model works, one part at a time, on the page where it shows up."

## 0:20 Data and features (40 s)

**Do:** Show the activity diagram or pipeline slide. If you don't have one, point at the Vegas lines strip.

**Say:** "It starts with data. The ingest step downloads real NFL data from nflverse going back to 2015:
weekly player stats, play-by-play, snap counts, depth charts, injury reports, weather, and Vegas betting
lines. That becomes one row for every player in every game. Next, the feature step turns those rows into
model inputs, like a player's recent usage, his share of red-zone touches, how good the opposing defense
is, and his team's Vegas implied total. One rule applies to every feature: it can only use games played
before that week. I have an automated test for that, so the model never sees the future."

## 1:00 The weekly model + This week page (1 min)

**Do:** Click **This week**. Leave it on **PPR**.

**Say:** "This is the weekly model's output. It doesn't predict fantasy points directly. For each position,
a gradient boosting model predicts each stat separately: passing yards, touchdowns, receptions, and so on.
Then two corrections run. A calibration step fixes the projections at the very top, which the model ran a
little too high. And a chance-he-plays step multiplies by how often players with that injury status and
depth chart spot actually played. That's why players who are out show zero."

**Do:** Point at **Chance he plays** and an injury tag, then **Likely range**.

**Say:** "The likely range comes from the model's past mistakes on similar projections. The final number is
a blend: my model, ESPN, and FantasyPros, a third each. In testing, the blend was more accurate than any of
them alone."

## 2:00 Scoring engine + New league (35 s)

**Do:** Click **New league**. Name it "League 1 Demo", 10 teams, one Superflex slot, 0.1 points per
passing yard. **Save league**. Go back to **This week** and choose **League 1 Demo**. Point at a QB.

**Say:** "Because the model predicts stats instead of points, a scoring engine can score them with any
league's rules. My league gives 0.1 points per passing yard and has a Superflex slot. When I switch to it,
quarterbacks jump, because passing yards are worth more here."

## 2:35 My lineup (25 s)

**Do:** Click **My lineup**. **Add** 6-8 players from your real team. Point at a **close call** tag if
one shows.

**Say:** "My lineup takes my real roster and fills the best legal starting lineup for my league's slots. If
a bench player is within a point and a half of a starter, it flags a close call, because the projections
can't really separate them."

## 3:00 Season model + Rankings (25 s)

**Do:** Click **Rankings**. Point at **Our preseason rank**.

**Say:** "For the draft, there's a second model, the season model. It predicts a player's total points for
the whole season, including games he misses, using last season, age, draft slot, team changes, and Vegas
win totals. This column shows where it ranked each player before the season."

## 3:25 Draft recommender + Draft room (1 min)

**Do:** Click **Draft**. **League 1 Demo**, slot 1, **Mock draft** on, **Start draft**.

**Say:** "The draft recommender uses the season projections. For each top candidate, it drafts him, then
simulates the rest of the draft hundreds of times. The other teams pick by average draft position with some
randomness, like real people do. It scores my final roster each time and recommends the pick with the best
average team."

**Do:** When the recommendation shows, point at its reasons. Click **Draft**. Point at **My team**.

**Say:** "It values each player by what he adds to my roster, not in general, so it won't suggest a third
quarterback. Here are the reasons in plain English. I'll take him, and the computer teams make their picks."

## 4:25 Does it work? (25 s)

**Do:** Results slide, or `docs/reports/final_exam_2025_draft.md`.

**Say:** "To test it fairly, I kept the whole 2025 season hidden and wrote the pass rules before running it.
The draft recommender beat drafting by ADP by about 60 points a season. The weekly blend had the smallest
average error, and its start/sit picks tied ESPN."

## 4:50 Close (10 s)

**Say:** "That's Who Should I Draft. The code, README, and test procedure are on GitHub. Thanks for
watching."
