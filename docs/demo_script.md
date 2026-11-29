# Demo script: YouTube video + live presentation (SCRUM-71)

Target: **about 8 minutes** (the video must be 5-10). Times are cumulative. Say the "Say" lines in your own
words; the "Do" lines are what to click.

## Before recording (10 minutes)

1. Get the newest week: `python -m src.predict --season 2026 --week <this week>` (or let the scheduled run do it).
2. Start the site: `.\scripts\run_app.ps1` (Mac: `./scripts/run_app.sh`), open http://127.0.0.1:5050.
3. Browser: full screen, zoom 110-125% so text is readable in the video, close other tabs, notifications off.
4. Delete any test league named "League 1 Demo" from an earlier take (Leagues page, Delete).
5. Have `docs/reports/final_exam_2025_weekly.md` open in a second tab for the results part.
6. Recording: Windows `Win+Alt+R` (Xbox Game Bar) or OBS; Mac `Cmd+Shift+5`. Record the browser window plus mic.

## 0:00 Intro (30 s)

**Say:** "This is Front Office, my project Who Should I Draft? It's an AI fantasy football assistant: it
projects every player from real stats, matchups, Vegas lines, weather and injury news, and helps with two
decisions: who to draft, and who to start each week, in your own league's scoring."

**Do:** show the home page. Point at the Vegas lines strip across the top: "These are this week's betting
lines; the model uses them."

## 0:30 Set up your league (1 min)

**Do:** click **New league**. Name it "League 1 Demo". Set Teams 10, Superflex 1, Points per passing yard
**0.1**. Click **Save league**.

**Say:** "Every league scores differently. My real league gives 0.1 points per passing yard, and this one has
a Superflex slot. Everything on the site adapts to these rules." Show the green "Saved..." message.

## 1:30 This week: start/sit projections (1 min 45 s)

**Do:** click **This week**. Pick **Standard PPR** first, then switch to **League 1 Demo**.

**Say:** "Every player's projection for this week. The number is a blend: my model averaged with ESPN and
FantasyPros, because blending beat any single source in testing. When I switch to my league, quarterbacks
jump: 0.1 per passing yard is worth a lot more."

**Do:** point at one QB's number before and after. Then point at **Likely range**, **Chance he plays** and
a Questionable / Out tag. Click the **SUPERFLEX** filter.

**Say:** "Players who are ruled out get zero, questionable players are discounted by their chance of
playing, and the range shows how uncertain each projection is. The projections are re-run before each game
slot, so injury news gets picked up."

## 3:15 Rankings (40 s)

**Do:** click **Rankings**.

**Say:** "Season leaders across every position, tagged WR1, RB1 and so on, and this column shows where my
preseason projection ranked each player, so you can see what the model got right and wrong."

## 3:55 My lineup (50 s)

**Do:** click **My lineup**. Add 8-10 players from your real team with the search box and **Add**.

**Say:** "Type in your roster and it builds the best starting lineup for your league's slots, and flags the
close calls, where the bench player is within a point and a half."

## 4:45 Draft room: mock draft (2 min)

**Do:** click **Draft**. Pick **League 1 Demo** (or Standard PPR), slot 1, keep **Mock draft** ticked,
click **Start draft**.

**Say:** "Draft day. I'm on the clock at pick 1. It simulates the rest of the draft hundreds of times and
recommends the pick that builds the best team, with plain-English reasons."

**Do:** read the top recommendation's reasons. Click **Draft** on it. Let the computer teams pick. Show
**My team** (starters + bench). Make one more pick. Click **Undo** once to show it.

**Say:** "The other eleven teams draft the way real people do, by average draft position. The
recommendation changes with my roster: it won't tell me to take a third quarterback."

## 6:45 Does it work? (1 min)

**Do:** switch to the results tab (final exam report) or the results slide.

**Say:** "I tested it on the entire 2025 season, which I kept hidden until the end, with the pass rules
written down first. The weekly blend had the smallest average miss of every source, slightly ahead of ESPN.
The draft recommender beat drafting by ADP by about 60 points a season. Start/sit picks against ESPN were a
tie: I report that honestly."

## 7:45 Close (15 s)

**Say:** "That's Front Office. The code, the test procedure and all the reports are on GitHub. Thanks for
watching."

## If something breaks during the live presentation

- Site won't start: show the screenshots in the slides and the recorded video instead.
- Recommendation slow (normally ~7 s): keep talking through the board while it loads.
- No newest week: the page shows the most recent saved run; say which week it is.

## Rehearsal log

| date | length | notes |
|---|---|---|
| | | |
| | | |
