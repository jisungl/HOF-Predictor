Dashboard: https://nfl-qb-hof-predictor.onrender.com/


## 1. Introduction and Problem Selection

The Pro Football Hall of Fame is the highest individual honor in American Football. Acceptance depends on a selection committee, and because it 
is subjective, it is a highly debated topic in football. The media and fans argue year by year over whether someone's career is worthy of the Hall of Fame. We claim that this decision is largely dependent on data. Using a quarterback's statistics and accolades, we aim to predict with binary classification how likely he is to be inducted. Given that Quarterback is the position with the most complete statistics and the most attention, we found this a natural place to start. 

Modeling this tells us not only what the committee has valued historically (regular-season production, playoff success, individual honors)
in retired quarterback careers, but also how active or not-yet-eligible careers of quarterbacks like Patrick Mahomes or Joe Burrow compare with the historic greats. We chose this problem because we are interested in football, and because the outcome is well-defined and publicly recorded. 


## 2. Dataset Summary

All of our data comes from Pro Football Reference (PFR, pro-football-reference.com), a library of Sports Reference. It is the industry standard source for public historical NFL statistics, widely used by many media analysts, researchers, and journalists.

We first worked with a Kaggle dataset of NFL game logs, but checking against HOF Quarterbacks and the following results of its model, we decided that the dataset was too incomplete;  it only went up to the 2016 season, and several relevant HOF quarterbacks like Joe Montana and Terry Bradshaw were missing. 

Since PFR lists passing and rushing stats year by year, separating regular seasons and post seasons, we needed to combine over 200 unique CSVs for our desired dataset. For effiency, we collected data by producing a JavaScript web scraper. PFR uses bot protection, so the standard Python requests were blocked. The scraper produced six raw datasets (stored in data/raw):

1. regular_season_passing.csv: regular season passing stats per player, per season with games played, starts, record, completions, attempts, yards, touchdowns, interceptions, passer rating, sacks, and season awards
2. playoff_passing.csv: the same passing stats for the playoff games.
3. regular_season_rushing.csv: regular season rushing stats per player, per season, with rushing attempts, rushing yards, rushing touchdowns, and fumbles
4. playoff_rushing.csv: the same rushing stats for playoff games
4. sb_qbs.csv: the starting quarterback's stats for each team in every Super Bowl from the 1970 season to 2025 season.
5. all_hof_players.csv: every member of the Pro Football HOF with position, induction year, Pro Bowls, and first-team All-Pro selections.

These datasets also contain each player's unique PFR player ID, which lets us join records for the same player without relying on duplicate names. We limited players to quarterbacks who debuted in 1970 or later, since 1970 is the first season after the NFL-AFL merger, and players from before this era have drastically different stats, and therefore different standards for being inducted. The scraper itself scrapes data since the 1960s, only to detect quarterbacks who have an earlier debut than 1970 and remove them, even if they have valid career stats past the 1970. And although the playoff_passing.csv contains all required superbowl passing and rushing stats, sb_qbs is still required for the purpose of ensuring we correctly identified quarterbacks who appeared in/won a Superbowl: Playoff win-loss cannot reliably tell us who reaches or wins a Superbowl, since a Super Bowl loser and a conference championship loser can both be 2-1. And in some years,a team used more than one starting QB in the playoffs, so a QB (like Bob Griese) can be just 1-0 and still have won a Superbowl.

Note: these datasets are scrapable through the instructions listed at the top of scraping/scrape_pfr.js


## 3. Data Preparation

We split the cleaning into two stages. 

#### Pre (cleaning/pre/pre_merge_cleaning.ipynb)
Before merging the per-player-per-year datasets into one career row per quarterback, we filtered to quarterbacks first. PFR's passing table contains all players who threw a pass, which includes other positions like runningbacks and wide receivers who don't predominantly throw the ball. We define a QB as anyone who was listed at QB in at least one season. We could not filter by row, since some players like Danny White was listed as a punter some years of his career, while still being the active quarterback for all of them. Filtering by rows would remove those seasons from his career.

When a player changes teams mid season, PFR lists one row per team, plus another combined row labeled 2TM or 3TM. Keeping all of them would double count those seasons, so we only kept the combined row, since it correctly holds his full season totals, and we verified that there is only one row per player per season in every file.

PFR keeps records as "W-L-T" (e.g. 10-6-1). We split these into separate wins, losses, and ties columns for the regular season, and wins and losses for the playoffs. Seasons where the QB has starts but no recorded record were left missing so they would not distort win percentage.

PFR keeps all awards in one column as one text field separated by commas. We spllit these into 0/1 column per award: Pro Bowl, first-team All-Pro, second-team All-Pro, MVP Winner, MVP 2nd place, MVP 3rd place, Offensive Player of the Year, and Superbowl MVP (in the playoff data).

#### Post (cleaning/post/post_merge_cleaning.ipynb)

Season-level counting stats (games played, starts, wins, losses, completions, attempts, yards, touchdowns, interceptions, sacks, rushing yards, rushing touchdowns, and award counts) were summed into career totals per QB, keeping regular season and playoff stats separate, then joined with Super Bowl and Hall of Fame data using player ID for the HOF and Super Bowl win/appearance columns.

We recalculated rate statistics. Values like season passer ratings and completion percentages cannot be averaged into a career rating, since seasons with different stats would be weight the same. We recalculated career passer rating from career totals using the official NFL formula and completion percentage, yards per attempt, TD/INT ratio, and touchdowns/interceptions/yards per game. Win percentage counts ties as half a win. For the TD/INT ratio, QBs with >0 TDs but zero INTs get TD - INT = TD as their ratio instead of an undefined number.

QBs with no playoff games get 0 for playoff counts (wins, Superbowl appearances, etc), but their playoff rate stats (playoff passter rating, playoff win %) are left missing since filling them in with 0 would imply extremely poor playoff performance.

We created a debut decade to group players roughly by their era. This is important in analysis to account for how passing numbers have risen over time as the sport evolves. Playoff tier summarizes postseason success into four generalized levels of no playoffs, made playoffs, won 1+ playoff game, and won a superbowl.

Players become eligible for the HOF five year after retiring. We define hof_eligible as 1 if a quarterback's last season was 2020 or earlier and active as 1 if he played in 2025 (last season). These cannot be model inputs. Eligibility decides which players the models trains on (eligible), and which players it tests/predicts on (non-eligible). Otherwise, a model would learn that a career like Tom Brady should not enter the HOF, which should not happen.

After these filters, we had 701 QBs. Most of them are backups with only a few starts/games played. To limit the effect of these QBs on the model, we required at least 32 regular-season starts, which is around two full seasons as a starter. The cutoff obviously removes no HOF players and keeps the younger current starters like CJ Stroud and Brock Purdy who would be dropped by a higher cutoff.

After both stages, we verified that there is one row per quarterback (206 total) with the following 59 columns:  
  - `name`: Player's name
- `player_id`: PFFs unique player ID
- `reg_wins`: Regular-season wins as a starting QB
- `reg_losses`: Regular-season losses as a starting QB
- `reg_ties`: Regular-season ties as a starting QB
- `reg_win_pct`: Regular-season win percentage as a starter: (W + 0.5×T) / (W + L + T)
- `po_wins`: Playoff wins as a starting QB
- `po_losses`: Playoff losses as a starting QB
- `po_win_pct`: Playoff win percentage as a starter
- `sb_wins`: Super Bowls won as the starting QB
- `sb_appearances`: Super Bowls played in as the starting QB
- `reg_pass_rtg`: Career regular-season passer rating
- `reg_cmp`: Career regular-season pass completions
- `reg_att`: Career regular-season pass attempts
- `reg_cmp_pct`: Career regular-season completion percentage
- `reg_td`: Career regular-season passing touchdowns
- `reg_int`: Career regular-season interceptions thrown
- `reg_td_int_ratio`: Regular-season touchdowns divided by interceptions
- `reg_yds`: Career regular-season passing yards
- `reg_td_per_g`: Regular-season passing touchdowns per regular-season game played
- `reg_int_per_g`: Regular-season interceptions per regular-season game played
- `reg_yds_per_g`: Regular-season passing yards per regular-season game played
- `reg_yds_per_att`: Regular-season passing yards per pass attempt
- `reg_rush_yds`: Career regular-season rushing yards
- `reg_rush_td`: Career regular-season rushing touchdowns
- `po_pass_rtg`: Career playoff passer rating, recalculated from career playoff totals
- `po_cmp`: Career playoff pass completions
- `po_att`: Career playoff pass attempts
- `po_cmp_pct`: Career playoff completion percentage
- `po_td`: Career playoff passing touchdowns
- `po_int`: Career playoff interceptions thrown
- `po_td_int_ratio`: Playoff touchdowns divided by interceptions
- `po_yds`: Career playoff passing yards
- `po_td_per_g`: Playoff passing touchdowns per playoff game played
- `po_int_per_g`: Playoff interceptions per playoff game played
- `po_yds_per_g`: Playoff passing yards per playoff game played
- `po_yds_per_att`: Playoff passing yards per pass attempt
- `po_rush_yds`: Career playoff rushing yards
- `po_rush_td`: Career playoff rushing touchdowns
- `games_played`: Total games played, regular season + playoffs
- `reg_starts`: Regular-season games started
- `seasons_played`: Number of distinct seasons in which he threw at least one pass
- `first_season`: First season with a pass attempt
- `last_season`: Most recent season with a pass attempt (up to 2025)
- `debut_era`: Decade of his first season (1970s, 1980s, 1990s, 2000s, 2010s, 2020s)
- `playoff_tier`: Highest level of postseason success: No playoffs, Made playoffs, Won playoff game, or Won Super Bowl
- `sacks`: Times sacked, regular season + playoffs
- `fumbles`: Fumbles, regular season + playoffs
- `ap_mvp_1st`: Number of AP MVP awards won
- `ap_mvp_2nd`: Number of 2nd-place finishes in AP MVP voting
- `ap_mvp_3rd`: Number of 3rd-place finishes in AP MVP voting
- `all_pro_1st`: Number of first-team AP All-Pro selections
- `all_pro_2nd`: Number of second-team AP All-Pro selections
- `ap_opoy`: Number of AP Offensive Player of the Year awards won
- `pro_bowl`: Number of Pro Bowl selections
- `sb_mvp`: Number of Super Bowl MVP awards
- `active`: Actively Playing
- `hof_eligible`: Eligiblity for HOF
- `hof`: 1 if inducted into the Pro Football Hall of Fame, 0 otherwise


## 4. EDA
We explored three main questions throughout our project:
1. **What Separates Hall of Famers?**
As a basis for our model, we compared the median HOF QB with the median eligible QB who was not inducted. Each bar shows the median of the group among all 206 QBs.
![alt text](figures/eda/q1_hof_vs_nonhof.png)
The median HOF ranks in the top 10-15% in almost every stat, while the median non-HOF QB is below the 50th percentile for all of them. The clearest gaps are in awards and postseason success, as the median HOF has 2.5 Super Bowl appearances, 7.5 Pro Bowls and 1 MVP, while the median non-HOF has just half a Pro Bowl.

    We also found it interesting while modeling that one of the consistently highly telling features was playoff interceptions.
![alt text](figures/eda/q1_top10_playoff_ints.png)
Although interceptions is a stat QBs want to avoid, having a high number of interceptions means that a QB has been to the playoffs on many occasions, played in many playoff games, and had enough success to even have the chance to throw a high number of interceptions.

    Also surprising was the Pro Bowl award being the highest predictive feature of all the awards. Compared to other awards, players with the highest number of Pro Bowls, who are shown below, were often picked to be in the HOF.
![alt text](figures/eda/q1_top10_pro_bowls.png)


2. **How do Quarterback Stats change over Time/Eras?**
One of the issues we foresaw when starting the project was that there is a slight disconnect between what we can reasonably model and the reality of HOF inductions. QB play improves throughout the years decade by decade. We often say that the game has "changed," as as a result, the stats for more recent quarterbacks are significantly better than those of older generations. Since our model trains on eligible quarterbacks only, the recent, and mostly non-eligible quarterbacks, would not have their stats properly reviewed by the models.

    We checked whether stats are comparable across eras by looking at the median QB in each debut decade
![alt text](figures/eda/q2_median_qb_by_decade.png)
![alt text](figures/eda/q2_era_change.png)
Passing has changed drastically over the years. From the 1970s debuts to the 2020s debuts, the median passer rating rose 31%, yards increased 46%, and TD/INT ratio rose 164%, while interception rate dropped by over half. Although yards per attempt looks to have changed minimally, a small change in yards per attempt is actually a much larger difference that it seems in football. A 1970s HOF QB can therefore have a lower passer rating than a modern backup, so just efficiency stats can favor recent quarterbacks. This is one of the reasons we leaned on awards and rate stats in our models more than we initially expected.

3. **How does the Clustering Model Separate QBs**
The later section on Unsupervised Learning speaks on the modeling logistics of clustering, but we utilized clustering as a method of EDA, so we included this portion.

      Using the four archetypes from our K-means model (Section 6), we looked at how stats differ between the four main archetypes of QBs.
![alt text](figures/eda/q3_stats_by_archetype.png)
Each archetype stands out on different stats. The Elite QBs are far above everyone else in terms of Pro Bowls, playoff wins, and Super Bowl appearances, and also have the longest careers. Dual threats, who run the ball a lot, stand out on their rushing metrics, and are otherwise pretty spread out on average. Starters are slightly above average across the board, and short-term starters are below average in everything. 

    ![alt text](figures/eda/q3_archetype_mix_by_era.png)
The archetype distribution has shifted over time. Short-term starters made up 73% of the 1970s debuts but only 14% of 2020s, while dual-threats went from 0 in the 1970s to about 30% in the 2010s and 2020s, reflecting the rise of mobile quarterbacks. The 2020s have no elite QBs yet, since those careers have yet to been active long enough to stand out.


## 5. Logistic Regression

Our main model is a logistic regression model with ridge regularization that predicts whether or not quarterbacks would make the hall of fame. The dataset contains 206 quarterbacks, 150 of which are eligible for the HOF, and 56 of which are not. The non-eligible quarterbacks either have not been retired for long enough to be in hall of fame consideration (i.e. Tom Brady, Ben Roethlisberger, Philip Rivers) or quarterbacks who are still playing (i.e. Patrick Mahomes, Josh Allen, Lamar Jackson). To build the model, we decided to use the 150 eligible quarterbacks, as this group contains the quarterbacks who are already in the hall of fame as well as those who are eligible but were not voted in. We trained the model on 80% of these quarterbacks, and tested it on the other 20%. The proportion of hall of fame quarterbacks to non-hall-of-fame quarterbacks is the same (about a 90%/10% split) in both samples.

We first tested multiple different logistic regression models, some with regularization and some without, to see how their results compared. A common theme we found was that using Lasso regularization tended to be problematic, as many of the features in the dataset are correlated with each other. This makes sense, as high values in one stat normally are found with high values of another. For example, if a quarterback has a large number of pass attempts, they also will most likely have a lot of passing yards, passing touchdowns, and interceptions. This leads to Lasso picking one of the correlated features arbitrarily, and setting the rest of them to 0. Because of this, we found the ridge regression models performed better than their lasso counterparts, which lead to us deciding to go with ridge for our final model.

After thorough testing on the eligible quarterbacks, we then moved to testing the models with non-eligible quarterbacks. As a group, we decided on a list of 11 quarterbacks from the non-eligibles that we felt should make the hall of fame, and compared those expectations to the predicted probabilities of our model. 

In the end, we settled on a logistic model using ridge regularization that uses all of the important numeric features in the dataset. The list of the features can be seen in the `logistic_model.ipynb` notebook. The most impactful features after regularization were found to be playoff interceptions, pro bowls, and pro bowls per season, among others. Testing the model on the eligible quarterbacks lead to promising results, such as high precision, recall, and ROC AUC values of 0.82, 0.82, and 0.99 respectively, as well as a low log loss of 0.05. The result that lead us to pick this model, however, was its ability to perform well on the non-eligible quarterbacks. Compared to the other models we tried, this model produced the most reasobable predicted probabilities for the non-eligible quarterbacks. With this model, 6 of the 11 quarterbacks we expected to make the hall of fame were predicted to get in when using a threshold of 0.3. We decide on this threshold because we felt it was the most fair, while also not being too lenient. The quarterbacks predicted to be in the hall of fame were Tom Brady, Patrick Mahomes, Ben Roethlisberger, Josh Allen, Russell Wilson, and Aaron Rodgers. Philip Rivers and Matt Ryan also got noticeably higher probabilities than the other quarterbacks.

## 6. Unsupervised Learning

Our main model is logistic regression since we are making predictions on whether a QB makes the HOF, so we mainly used clustering as part of data exploration to see what kinds of quarterbacks exist and how they connects to the HOF. The clustering models never see the HOF indicator variable, and groups QBS by how similar their stats are.

We clustered all 206 QBs on 8 selected features: 
- Regular-season starts 
- Win percentage-
- Passer rating 
- Passing Yards per game 
- Rushing yards per start 
- Pro Bowls 
- Playoff Wins 
- Superbowl Appearances

We did not use all of our features because many of them measure the same thing. Stats like completions, yards, and touchdowns mostly reflect the length of a career. 

The features were standardized so large-valued stats do not dominate small ones like award counts. We ran K-means for K = 1 to 10 and compared WCSS and their average silhouette score. The silhouette was highest at K = 2, but the groups were basically just short and long career lengths, which is not interesting. We chose K = 4, which had the most distinct and clearly interpretable groups:
- Short-term starters: Brief careers, little playoff success
- Dual-threats: QBs who also run the ball a lot
- Starters: Long, productive careers with moderate playoff success
- Elite QBs: Very long careers, winningrecords, many awards and deep playoff runs

All ten of the HOF eligible QBs in the elite cluster are Hall of Famers, while none of the short-terms starters are. Five QBs who are not yet eligible landed in the Elite cluster are Tom Brady, Patrick Mahomes, Aaron Rodgers, Ben Rothlisberger and Russell Wilson, who all have careers most fans expect to be inducted. In this way, this clustering model does sort of predict HOF inductions, though voters clearly do weight things beyond these features.

The overall silhouette of about 0.24 shows that there are real groupings, but also some overlap, which makes sense considering careers are on a spectrum. Short-term starters are the most clearly separated, while the starters and dual-threats contained more borderline players. 

As a check, we also ran a Ward hierarchical clustering, which agreed with K-means on 81% of QBs and produced a nearly identical Elite group. We kept k-means as the main focus  since the clusters were more balanced and easier to interpret.


## 7. AI Disclosure
- `scraping/scrape_pfr.js`

    The web scraper was generated with AI. The code was syntax-checked. Every season from 1970 to 2025 returned both a regular season and playoff table, so no seasons were skipped. No player whose first season was before 1970 remained in the output, and all 14 HOF QBs who debuted on or after 1970 remained in the output. We spot checked various quarterbacks in the output against their official stats to verify. 

- `cleaning/pre/pre_merge_cleaning.ipynb`

    We used AI to generate code for handling mid-season team changing QBs and award text parsing to split awards into different columns. We verified that each quarterback only appears once in each season and spot checked various QBs' awards.

- `cleaning/post/post_merge_cleaning.ipynb`

    We used AI to generate code for aggregating career stats into totals and joining on player ID for Superbowl/HOF data. We spot checked various QBs against their real stats and verified that every player ID appears exactly once. There are 51 Super Bowl wins total in the data. There are 56 since 1970, but 5 of them are won by QBs who debuted before 1970. We calculated rate stats with AI and spot checked against real QB stats. Completion % are all 0-100%, TD/INT edge cases are properly handled when INT = 0, and passer ratings are all between 0 and 158.3. Playoff rate stats are missing for QBs who never made it.

- `models/logistic_model.ipynb`

    We primarily used the tools to help us better understand course concepts, understand how to use different functions (such as `precision_score`, `recall_score`, etc.), and debug the code. AI was used to generate code as well, namely for helping with building logistic models with weighted class (what parameter to use), creating the new `HOF` column in the non-eligible dataframe with the labels we created, calculating the VIF values, and creating a table of the coef values for each feature from the model. To test the code, some parts we could check by simply outputting the result and seeing if they matched what we expect, such as the `HOF` column for example. For the table of coefficients, we could compare it directly to the coefficients output by sklearn. For the VIF values, we made a correlation matrix to verify the VIFs should be as high as they were. For the weighted classes, we were able to check the documentation for the `LogisticRegression` function to verify the `class_weights='balanced'` parameter did what we expected it to.

- `models/clustering.ipynb`
We used AI to help write the code for choosing K (running K-means from 1-10 and compare scores), the Ward hierarchical clustering check, and the plots for the radar charts, the each-stat-by-arch box plots, and the mixed bar charts. The K-means and Ward setup, the cluster numbering function, and the silhouette plot were adapted from the in-class notebooks. We verified that the cluster assignment s are reproducible and that every QB is assigned to exactly one cluster. We spot checked some QB's stats against their archetypes. Ward's WCSS was calculated by hand since sklearn doesnt provide it, and we checked that it was higher than K-means' WCSS, which we expected since K-means minimizes WCSS. We checked that the rader percentiles are all between 0-100 and the archetypes shares add up to 100% each, and the group sizes add up to 206.

- `EDA/eda.ipynb`
We used AI to help write the code for the HOF vs non-HOF percentile chart and the two era charts. For the HOF comparisons, we checked that only the 150 eligibles were used, and checked the group medians against the data. For the era charts, we checked the plotted medians against the printed table of medians by decade, and recalculated the % changed by hand.

- `dashboard/*`
The dashboard was built with AI. We decided what each tab should show and which models and charts to include. AI wrote the Plotly Dash code for the layout, callbacks, and stlying. We used the taste-skill Claude skill from (https://github.com/Leonxlnx/taste-skill). The models in qb_models reuse the same features, settings, and seeds as our notebook; they are there to reproduce our model on the dashboard. We verified that the results match our notebooks. We checked throughout the dashboard to ensure all the interactions in the charts showed the correct results. 