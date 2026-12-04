---
# Unlisted: a page, not a post, so it is not in the blog list, archives, feed or nav.
# To list it, move to _posts/2026-12-04-remote-weather-control.md and drop permalink + sitemap.
layout: post
permalink: /blog/2026/remote-weather-control/
sitemap: false
title: Removing Extreme Days by Dimming Sunlight Far Away
date: 2026-12-04 12:00:00
description: Controlling a region's hot and cold days without touching the region
tags: climate geoengineering
categories: research
related_posts: false
toc:
  sidebar: left
---

> **In short.** Can we remove a region's extreme hot and cold days without doing anything over the region itself? In a differentiable climate model we dim sunlight slightly, by at most 10%, over chosen grid cells far from a box in West Russia. A sensitivity map, obtained by differentiating the model, tells us which cells to dim so that the box is cooler, or warmer, 10 to 14 days later. Aimed at a single hot spell, it removes it; aimed at a cold spell, it warms the box instead. Run as a closed loop for 20 years, replanning every 5 days, it cuts the box's extreme days by **about half**, and the ones that remain are milder.
{: .block-tip }

## The problem

Earlier posts controlled time averages: [the mean land temperature of a warmer climate](/blog/2026/receding-horizon-climate-control/). Averages are the easy case, since a constant forcing already does most of the job. Here the target is the weather itself: individual hot and cold days in one region.

- **Model.** JAX-GCM, the same differentiable atmospheric model as before, on a coarse grid (about 4°), with a slab ocean and land surface so that surface temperatures respond.
- **Target.** Daily mean near-surface air temperature over land in a box over West Russia (48–63°N, 30–60°E).
- **Lever.** Dimming of sunlight at the top of the atmosphere, an idealized stand-in for stratospheric aerosols. Every grid cell can be dimmed separately, by up to 10%, except inside the box and in a zone around it (10° of latitude and 20° of longitude). The box must be reached from far away, through the weather.
- **Extreme days.** We use the box temperature *anomaly*, its departure from the usual temperature of that date. For each day of the year, a 20-year run without dimming gives two thresholds: 5% of days near that date are hotter than the hot-day threshold, and 5% are colder than the cold-day threshold.

The goal: **keep every day between the two thresholds.**

{% include theme_figure.liquid dir="rwc_web" stem="fig1_thresholds" title="One year without dimming against the thresholds" %}
<div class="caption">
    One year of the West Russia box without dimming (grey, 1 July to 30 June). Dashed: the hot-day threshold (orange) and the cold-day threshold (blue) of each day. Filled, with dots: the year's 18 hot and 15 cold extreme days, which the controller should remove.
</div>

A fixed pattern of dimming cannot do this. A hot spell needs cooling and a cold spell needs warming, and when either arrives depends on the weather. The dimming has to change with the weather.

## Which cells to dim

Because the model is differentiable, one backward pass gives, for every grid cell, how much a little dimming there would change the box temperature on chosen days ahead. We call this the **sensitivity map**. It depends on the current weather: a cell that cools the box today may warm it next week.

The rule is simple. Compute the map for the days we want to change, 10 to 14 days ahead, and dim by 10% every cell whose predicted benefit per unit of dimming is above a threshold. A lower threshold dims more cells. We measure the amount of dimming in **box areas dimmed by 10%**.

## A hot spell, removed

We first test the map on one hot spell. We take a spell from the run without dimming, go back to 10 days before its first hot day, compute the sensitivity map for its first 5 days, dim the cells it picks, and run the model forward again.

{% include theme_figure.liquid dir="rwc_web" stem="fig2_hot_spell" title="One hot spell with and without dimming" %}
<div class="caption">
    One summer, box temperature anomaly against day of the season (day 0 = 1 July). Grey: no dimming. Blue: weather-dependent pattern, chosen from the sensitivity map of that day's weather. Orange: the same amount of dimming in a fixed pattern (the average map of hot spells in other summers). All three runs start from the same state on day 23. Dark band: the 5 days aimed at.
</div>

- With the map's choice (blue), **no day of the spell is hot**: the peak falls from +6.4 K to +4.2 K, just under the threshold.
- The same amount of dimming in a fixed pattern (orange) leaves all 3 hot days in place.
- The runs stay together for about 5 days after dimming starts; the effect builds up over the following week.
- The amount of dimming here is 10 box areas dimmed by 10% (243 grid cells).

This is one spell. Over all 19 hot spells of 20 summers, at this amount of dimming, the map's choice removes **75%** of the summed degrees above the threshold, against 44% for the fixed pattern. Without being told when a spell comes, by targeting every 5-day block of the 20 summers 10 days ahead, hot days fall from 45 to 12; a fixed pattern with the same average dimming gives 40.

## A cold spell, warmed

Dimming cools where it is applied, but it reaches the box through the weather, so it can also **warm** the box. We flip the goal: penalize days below the cold-day threshold, and repeat the test that targets every 5-day block of 20 summers, 10 days ahead.

{% include theme_figure.liquid dir="rwc_web" stem="fig3_cold" title="Warming the box against cold days" %}
<div class="caption">
    20 summers in West Russia, each 5-day block targeted 10 days ahead from the weather without dimming. (a) Cold days per summer without dimming (grey) and with the warming map (blue), summers sorted by their cold days without dimming. (b) The same for the degrees below the cold-day threshold, summed over the targeted days. (c) Each block with dimming: the actual change of the cold spell against the change predicted by the sensitivity map; dashed: actual equals predicted.
</div>

- Cold days fall from **69 to 33**.
- No block got worse, and no block without a cold day gained one.
- Hot days barely change (45 to 46): the box is warmed when a cold spell is forecast, not all the time.

## The sensitivity map is right

Both tests rest on the map's predictions, and they hold:

- In the cold test (panel c above), the realised change is a median **0.91** of the predicted one (half of the blocks lie between 0.57 and 1.04).
- In a direct check, dimming the 28 cells the map ranks as most cooling changed the box temperature 20 days later by −1.44 K, against −1.39 K predicted (mean of 5 start dates), with the sign right in all 25 checks (5 dates, leads of 1 to 20 days).
- The 28 most warming cells also had the sign right in all 25 checks, but at 20 days they warmed the box less than predicted (+0.93 K against +1.44 K).

The map is reliable at 10 to 14 days, so it can be used to choose the dimming in a closed loop.

## The closed loop: a whole year, both signs

The tests above always start from the weather without dimming. In practice, each dimming changes the weather that follows, and the next plan must start from that changed weather. The closed loop does this:

1. Every 5 days, forecast the box temperature 10 to 14 days ahead from the current, already dimmed, state.
2. Compute the sensitivity map of the extreme days in that forecast, hot and cold together.
3. Dim the cells it picks for 5 days, then repeat.

We run it all year round for 20 years, with thresholds that follow the season. The movie shows one year.

{% include video.liquid path="assets/video/rwc_closed_loop_y05.mp4" class="img-fluid rounded z-depth-1" controls=true poster="/assets/img/rwc/movie_poster.png" %}
<div class="caption">
    One year of the closed loop (1 July 2007 to 29 June 2008), one frame per day. Map: temperature change caused by the dimming of the last two weeks (blue = cooler). Black dots: cells dimmed on that day. Thick rectangle: the box; dashed: the zone where no dimming is allowed. Middle: box temperature anomaly without dimming (grey) and with control (blue), with the two thresholds (dashed). Bottom: amount of dimming, orange when aimed at a hot spell, green when aimed at a cold spell.
</div>

- Dimming is mostly off: 28 of the year's 73 plans dim at all.
- Extreme days fall from 53 to 25 (hot 17 to 4, cold 36 to 21). This year has more extreme days than most; it was chosen for the movie.
- There is no time averaging: each plan acts on the hot or cold days forecast for the next two weeks.
- The dimming also changes the weather far from the box. The controller only looks at the box.

## Result: fewer and milder extreme days

After about a month the controlled run has different weather from the run without dimming, so single days cannot be compared. We compare all 20 years instead.

{% include theme_figure.liquid dir="rwc_web" stem="fig4_histogram" title="Extreme days over 20 years" %}
<div class="caption">
    All extreme days of 20 years in the West Russia box, by how far beyond that day's threshold they lie. Left: cold days (more extreme to the left). Right: hot days. Grey: no dimming. Blue: closed loop. Green: closed loop with more dimming (lower threshold on the predicted benefit).
</div>

| 20 years, West Russia | No dimming | Closed loop | More dimming |
|---|---|---|---|
| Hot days | 388 | 175 | 131 |
| Cold days | 379 | 229 | 165 |
| Cold days more than 5 K below the threshold | 32 | 1 | 3 |
| Most extreme cold day, below the threshold | 9.9 K | 6.1 K | 5.2 K |
| Most extreme hot day, above the threshold | 5.2 K | 3.0 K | 3.3 K |
| Average dimming, box areas at 10% | 0 | 1.4 | 3.1 |
{: .table .table-sm .table-hover }

- Extreme days fall by **47%** (767 to 404), and by **61%** with more dimming (to 296).
- The remaining extreme days are milder: the far tails of both sides are mostly gone.
- A second box, in central North America, gives a similar result: 695 extreme days fall to 332, and to 252 with more dimming.

## Caveats

- **Perfect forecast.** The controller forecasts with the model itself, from the exact current state. Real forecasts lose much of their skill at 10 to 14 days.
- **One coarse model.** Whether the remote links hold in other models or in the real atmosphere is untested.
- **Idealized lever.** Dimming at the top of the atmosphere, cell by cell, is a stand-in, not a proposal.
- **Winter is harder.** When the open-loop test targets hot spells month by month, it removes 66% of the summed degrees above the threshold in July but 11% in December to February.

## Takeaways

- **Remote dimming can steer a region's daily temperature** 10 to 14 days ahead, both cooler and warmer.
- **The dimming must follow the weather.** A fixed pattern of the same size does much less.
- **The sensitivity map is accurate enough to act on.** Its predicted changes match the realised ones.
- **In a closed loop over 20 years**, extreme days are about halved and the most extreme are mostly removed.
