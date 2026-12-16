# Advanced injury analytics for MLB_Starters_And_Injuries.csv
# Each "# %%" block can be pasted into its own cell in Project.ipynb.

# %% Setup
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv('MLB_Starters_And_Injuries.csv')

# Innings are stored in baseball notation (146.1 = 146 1/3), so convert to real innings
ip_whole = np.floor(df['p_formatted_ip'])
df['innings'] = ip_whole + (df['p_formatted_ip'] - ip_whole).round(1) * 10 / 3

# ---- Exclude non-pitching injuries -------------------------------------------------
# Set to False to use every IL stint again. Edit NON_PITCHING to change what is excluded.
EXCLUDE_NON_PITCHING = True
NON_PITCHING = {'COVID 19', 'Illness', 'Concussion', 'Head', 'Face', 'Heart', 'Stomach',
                'Undisclosed', 'Unspecified'}

df_all = df.copy()   # untouched copy with every IL stint


def pitching_only(row):
    """Drop non-pitching stints from one pitcher-season.
    injury_type and info list stints in the same order, separated by ';'.
    A stint like 'Shoulder / COVID 19' is kept because it includes a pitching injury."""
    if pd.isna(row['injury_type']):
        return pd.Series({'injury_type': np.nan, 'info': np.nan, 'IL_stints': 0,
                          'major_IL_stints': 0, 'minor_IL_stints': 0, 'days_missed': 0})
    injuries = [x.strip() for x in row['injury_type'].split(';')]
    stints = [x.strip() for x in row['info'].split(';')]
    keep = [(inj, st) for inj, st in zip(injuries, stints)
            if not all(part.strip() in NON_PITCHING for part in inj.split('/'))]
    if not keep:
        return pd.Series({'injury_type': np.nan, 'info': np.nan, 'IL_stints': 0,
                          'major_IL_stints': 0, 'minor_IL_stints': 0, 'days_missed': 0})
    major = sum('60-Day' in st for _, st in keep)
    return pd.Series({'injury_type': '; '.join(i for i, _ in keep),
                      'info': '; '.join(st for _, st in keep),
                      'IL_stints': len(keep),
                      'major_IL_stints': major,
                      'minor_IL_stints': len(keep) - major,
                      # days_missed is one total per season and can't be split by stint,
                      # so a season that still has a pitching injury keeps its full total
                      'days_missed': row['days_missed']})


if EXCLUDE_NON_PITCHING:
    cols = ['injury_type', 'info', 'IL_stints', 'major_IL_stints', 'minor_IL_stints', 'days_missed']
    df[cols] = df.apply(pitching_only, axis=1)[cols]
    for c in cols[2:]:
        df[c] = df[c].astype(float)
    all_stints = df_all['info'].dropna().str.count(';').add(1).sum()
    print(f'IL stints: {all_stints:.0f} total, {all_stints - df["IL_stints"].sum():.0f} non-pitching '
          f'excluded, {df["IL_stints"].sum():.0f} kept')
# -------------------------------------------------------------------------------------

df['injured'] = (df['IL_stints'] > 0).astype(int)

# Only pitcher-seasons that have velocity / spin data
vel_df = df.dropna(subset=['fastball_avg_speed']).copy()

# Thresholds (edit these to try different cut points)
VEL_BINS = [0, 90, 92, 94, 96, 200]
VEL_LABELS = ['<90', '90-92', '92-94', '94-96', '96+']
SPIN_BINS = [0, 2100, 2200, 2300, 2400, 5000]
SPIN_LABELS = ['<2100', '2100-2200', '2200-2300', '2300-2400', '2400+']
FB_BINS = [0, 45, 55, 65, 101]
FB_LABELS = ['<45%', '45-55%', '55-65%', '65%+']

vel_df['vel_bin'] = pd.cut(vel_df['fastball_avg_speed'], VEL_BINS, labels=VEL_LABELS, right=False)
vel_df['spin_bin'] = pd.cut(vel_df['fastball_avg_spin'], SPIN_BINS, labels=SPIN_LABELS, right=False)
vel_df['fb_bin'] = pd.cut(vel_df['n_fastball_formatted'], FB_BINS, labels=FB_LABELS, right=False)

BLUE, ORANGE, GRAY = '#4C78A8', '#F58518', '#9E9E9E'


def label_bars(ax, bars, fmt='{:.0f}', color='black'):
    for b in bars:
        h = b.get_height()
        if not np.isnan(h):
            ax.text(b.get_x() + b.get_width() / 2, h, fmt.format(h),
                    ha='center', va='bottom', fontsize=9, color=color)


# %% 1a. Injury types and velocity: average fastball velocity by injury type
# A season can list several injuries ("Elbow; Shoulder"), so split them into one row per injury
inj = vel_df.dropna(subset=['injury_type']).copy()
inj['injury'] = inj['injury_type'].str.split(';')
inj = inj.explode('injury').reset_index(drop=True)
inj['injury'] = inj['injury'].str.strip()

# Keep the most common types, group the rest as "Other"
TOP_N = 10
top_types = inj['injury'].value_counts().head(TOP_N).index
inj['injury_group'] = np.where(inj['injury'].isin(top_types), inj['injury'], 'Other')

by_type = (inj.groupby('injury_group')
              .agg(avg_velo=('fastball_avg_speed', 'mean'),
                   avg_spin=('fastball_avg_spin', 'mean'),
                   n=('fastball_avg_speed', 'size'))
              .sort_values('avg_velo'))
healthy_velo = vel_df.loc[vel_df['injured'] == 0, 'fastball_avg_speed'].mean()

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(by_type.index, by_type['avg_velo'], color=BLUE)
ax.axvline(healthy_velo, color=ORANGE, linestyle='--', linewidth=2,
           label=f'No IL stint: {healthy_velo:.1f} mph')
for b, v, n in zip(bars, by_type['avg_velo'], by_type['n']):
    ax.text(v, b.get_y() + b.get_height() / 2, f' {v:.1f} (n={n})', va='center', fontsize=9)
ax.set_xlim(by_type['avg_velo'].min() - 1.5, by_type['avg_velo'].max() + 1.5)
ax.set_xlabel('Avg Fastball Speed (mph)')
ax.set_title('Average Fastball Velocity by Injury Type')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('velocity_by_injury_type.png', dpi=300, bbox_inches='tight')
plt.show()


# %% 1b. Injury type mix within each velocity tier (share of injuries)
type_mix = pd.crosstab(inj['vel_bin'], inj['injury_group'], normalize='index') * 100
type_mix = type_mix[type_mix.sum().sort_values(ascending=False).index]  # biggest types first

fig, ax = plt.subplots(figsize=(11, 6))
type_mix.plot(kind='bar', stacked=True, ax=ax, colormap='tab20', width=0.8)
ax.set_xlabel('Fastball Velocity (mph)')
ax.set_ylabel('Share of Injuries (%)')
ax.set_title('Injury Type Mix by Velocity Tier')
ax.tick_params(axis='x', rotation=0)
ax.legend(title='Injury', bbox_to_anchor=(1.01, 1), loc='upper left')
plt.tight_layout()
plt.savefig('injury_type_mix_by_velocity.png', dpi=300, bbox_inches='tight')
plt.show()

# Arm injuries only (elbow, Tommy John, shoulder, forearm, etc.) as a rate per tier
arm_words = 'Elbow|Shoulder|Arm|Forearm|Tommy John|Rotator|UCL|Lat'
vel_df['arm_injury'] = vel_df['injury_type'].fillna('').str.contains(arm_words, case=False).astype(int)
print(vel_df.groupby('vel_bin', observed=False)['arm_injury'].mean().mul(100).round(1)
      .rename('% of pitcher-seasons with an arm injury'))


# %% 2a. Number of injuries at velocity and spin-rate tiers
def tier_summary(col):
    return (vel_df.groupby(col, observed=False)
                  .agg(pitcher_seasons=('injured', 'size'),
                       total_il_stints=('IL_stints', 'sum'),
                       pct_injured=('injured', 'mean'))
                  .assign(pct_injured=lambda t: t['pct_injured'] * 100))

vel_tiers = tier_summary('vel_bin')
spin_tiers = tier_summary('spin_bin')

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, tiers, xlabel in [(axes[0], vel_tiers, 'Fastball Velocity (mph)'),
                          (axes[1], spin_tiers, 'Fastball Spin Rate (rpm)')]:
    x = np.arange(len(tiers))
    bars = ax.bar(x, tiers['total_il_stints'], color=BLUE, label='Total IL Stints')
    label_bars(ax, bars)
    ax.set_xticks(x, tiers.index)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Total IL Stints')

    ax2 = ax.twinx()
    ax2.plot(x, tiers['pct_injured'], color=ORANGE, marker='o', linewidth=2,
             label='% of Pitchers Injured')
    for xi, v in zip(x, tiers['pct_injured']):
        ax2.annotate(f'{v:.0f}%', (xi, v), xytext=(0, 8), textcoords='offset points',
                     ha='center', color=ORANGE, fontsize=9, fontweight='bold')
    ax.set_ylim(0, tiers['total_il_stints'].max() * 1.15)
    ax2.set_ylabel('% of Pitcher-Seasons with an IL Stint')
    ax2.set_ylim(0, 100)

    for xi, n in zip(x, tiers['pitcher_seasons']):
        ax.text(xi, 0, f'n={n}', ha='center', va='bottom', color='white', fontsize=8)

    l1, lab1 = ax.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lab1 + lab2, loc='upper left', fontsize=9)

axes[0].set_title('IL Stints by Velocity Tier')
axes[1].set_title('IL Stints by Spin Rate Tier')
plt.tight_layout()
plt.savefig('il_stints_by_velocity_and_spin_tiers.png', dpi=300, bbox_inches='tight')
plt.show()


# %% 2b. Injury rate at or above each threshold (cumulative)
vel_thresholds = np.arange(88, 98)
spin_thresholds = np.arange(2000, 2550, 50)

vel_curve = pd.DataFrame({
    't': vel_thresholds,
    'pct': [vel_df.loc[vel_df['fastball_avg_speed'] >= t, 'injured'].mean() * 100 for t in vel_thresholds],
    'n': [(vel_df['fastball_avg_speed'] >= t).sum() for t in vel_thresholds]})
spin_curve = pd.DataFrame({
    't': spin_thresholds,
    'pct': [vel_df.loc[vel_df['fastball_avg_spin'] >= t, 'injured'].mean() * 100 for t in spin_thresholds],
    'n': [(vel_df['fastball_avg_spin'] >= t).sum() for t in spin_thresholds]})

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, c, xlabel, color in [(axes[0], vel_curve, 'Velocity at or Above (mph)', BLUE),
                             (axes[1], spin_curve, 'Spin Rate at or Above (rpm)', ORANGE)]:
    ax.plot(c['t'], c['pct'], marker='o', linewidth=2, color=color)
    for t, p, n in zip(c['t'], c['pct'], c['n']):
        ax.text(t, p, f'{p:.0f}%\nn={n}', ha='center', va='bottom', fontsize=8)
    ax.axhline(vel_df['injured'].mean() * 100, color=GRAY, linestyle='--', label='All pitchers')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('% of Pitcher-Seasons with an IL Stint')
    ax.legend(loc='upper left')
axes[0].set_title('Injury Rate Above Velocity Thresholds')
axes[1].set_title('Injury Rate Above Spin Rate Thresholds')
plt.tight_layout()
plt.savefig('injury_rate_above_thresholds.png', dpi=300, bbox_inches='tight')
plt.show()


# %% 2c. Velocity x spin heatmap of injury rate
heat = vel_df.pivot_table(index='vel_bin', columns='spin_bin', values='injured',
                          aggfunc='mean', observed=False) * 100
counts = vel_df.pivot_table(index='vel_bin', columns='spin_bin', values='injured',
                            aggfunc='size', observed=False)

fig, ax = plt.subplots(figsize=(9, 6))
im = ax.imshow(heat.values, cmap='Oranges', aspect='auto')
ax.set_xticks(range(len(heat.columns)), heat.columns)
ax.set_yticks(range(len(heat.index)), heat.index)
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        v, n = heat.values[i, j], counts.values[i, j]
        if not np.isnan(v):
            ax.text(j, i, f'{v:.0f}%\nn={int(n)}', ha='center', va='center', fontsize=9)
ax.set_xlabel('Fastball Spin Rate (rpm)')
ax.set_ylabel('Fastball Velocity (mph)')
ax.set_title('% of Pitcher-Seasons with an IL Stint: Velocity x Spin')
fig.colorbar(im, ax=ax, label='% Injured')
plt.tight_layout()
plt.savefig('injury_rate_velocity_spin_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()


# %% 3. Injuries and innings by fastball usage
fb = (vel_df.groupby('fb_bin', observed=False)
            .agg(pitcher_seasons=('injured', 'size'),
                 avg_innings=('innings', 'mean'),
                 total_innings=('innings', 'sum'),
                 total_il_stints=('IL_stints', 'sum'),
                 pct_injured=('injured', 'mean'),
                 avg_days_missed=('days_missed', 'mean')))
fb['pct_injured'] *= 100
fb['il_per_100_ip'] = fb['total_il_stints'] / fb['total_innings'] * 100
print(fb.round(2))

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
x = np.arange(len(fb))

# Left: injury rate (bars) vs average innings (line)
ax = axes[0]
bars = ax.bar(x, fb['pct_injured'], color=BLUE, label='% Injured')
label_bars(ax, bars, '{:.0f}%')
ax.set_xticks(x, fb.index)
ax.set_xlabel('Fastball Usage (% of pitches)')
ax.set_ylabel('% of Pitcher-Seasons with an IL Stint')
ax2 = ax.twinx()
ax2.plot(x, fb['avg_innings'], color=ORANGE, marker='o', linewidth=2, label='Avg Innings')
for xi, v in zip(x, fb['avg_innings']):
    ax2.annotate(f'{v:.0f} IP', (xi, v), xytext=(0, 8), textcoords='offset points',
                 ha='center', color=ORANGE, fontsize=9, fontweight='bold')
ax2.set_ylabel('Avg Innings Pitched')
ax.set_ylim(0, fb['pct_injured'].max() * 1.25)
ax2.set_ylim(0, fb['avg_innings'].max() * 1.25)
l1, lab1 = ax.get_legend_handles_labels()
l2, lab2 = ax2.get_legend_handles_labels()
ax.legend(l1 + l2, lab1 + lab2, loc='upper center', ncol=2)
ax.set_title('Injury Rate and Innings by Fastball Usage')

# Right: IL stints per 100 innings (adjusts for workload)
ax = axes[1]
bars = ax.bar(x, fb['il_per_100_ip'], color=ORANGE)
label_bars(ax, bars, '{:.2f}')
for xi, n in zip(x, fb['pitcher_seasons']):
    ax.text(xi, 0, f'n={n}', ha='center', va='bottom', color='white', fontsize=8)
ax.set_xticks(x, fb.index)
ax.set_xlabel('Fastball Usage (% of pitches)')
ax.set_ylabel('IL Stints per 100 Innings')
ax.set_title('IL Stints per 100 Innings by Fastball Usage')

plt.tight_layout()
plt.savefig('injuries_innings_by_fastball_usage.png', dpi=300, bbox_inches='tight')
plt.show()


# %% 4. Total days missed vs velocity
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Left: every injured pitcher-season, with a linear trend line
injured = vel_df[vel_df['days_missed'] > 0]
ax = axes[0]
ax.scatter(injured['fastball_avg_speed'], injured['days_missed'], alpha=0.4, color=BLUE, s=20)
slope, intercept = np.polyfit(injured['fastball_avg_speed'], injured['days_missed'], 1)
xs = np.linspace(injured['fastball_avg_speed'].min(), injured['fastball_avg_speed'].max(), 100)
r = np.corrcoef(injured['fastball_avg_speed'], injured['days_missed'])[0, 1]
ax.plot(xs, slope * xs + intercept, color=ORANGE, linewidth=2,
        label=f'Trend: {slope:+.1f} days per mph (r = {r:.2f})')
ax.set_xlabel('Avg Fastball Speed (mph)')
ax.set_ylabel('Days Missed')
ax.set_title('Days Missed vs Velocity (injured seasons)')
ax.legend(loc='upper left')

# Right: total days missed in each velocity tier
days_tot = vel_df.groupby('vel_bin', observed=False)['days_missed'].sum()
ax = axes[1]
bars = ax.bar(days_tot.index.astype(str), days_tot.values, color=BLUE)
label_bars(ax, bars, '{:,.0f}')
ax.set_xlabel('Fastball Velocity (mph)')
ax.set_ylabel('Total Days Missed')
ax.set_title('Total Days Missed by Velocity Tier')

plt.tight_layout()
plt.savefig('days_missed_and_velocity.png', dpi=300, bbox_inches='tight')
plt.show()


# %% 5. Average days missed across velocity tiers
avg_days = (vel_df.groupby('vel_bin', observed=False)
                  .agg(avg_all=('days_missed', 'mean'),
                       n_all=('days_missed', 'size')))
avg_days['avg_injured'] = injured.groupby('vel_bin', observed=False)['days_missed'].mean()
avg_days['n_injured'] = injured.groupby('vel_bin', observed=False)['days_missed'].size()

x = np.arange(len(avg_days))
w = 0.38
fig, ax = plt.subplots(figsize=(10, 6))
b1 = ax.bar(x - w / 2, avg_days['avg_all'], w, color=BLUE, label='All pitcher-seasons')
b2 = ax.bar(x + w / 2, avg_days['avg_injured'], w, color=ORANGE, label='Injured seasons only')
label_bars(ax, b1, '{:.1f}')
label_bars(ax, b2, '{:.1f}')
ax.set_xticks(x, [f'{t}\n(n={a} / {i})' for t, a, i in
                  zip(avg_days.index, avg_days['n_all'], avg_days['n_injured'])])
ax.set_xlabel('Fastball Velocity (mph)   (n = all / injured)')
ax.set_ylabel('Average Days Missed')
ax.set_title('Average Days Missed by Velocity Tier')
ax.set_ylim(0, avg_days['avg_injured'].max() * 1.2)
ax.legend(loc='upper center', ncol=2)
plt.tight_layout()
plt.savefig('avg_days_missed_by_velocity.png', dpi=300, bbox_inches='tight')
plt.show()


# %% 6a. Injury prevalence by share of hot, warm and cold tempos
# freq_hot / freq_warm / freq_cold are the share of pitches thrown at each tempo.
# Each share is split into quintiles (5 equal-sized groups) because the three ranges differ a lot
# (cold is usually under 10%, warm usually over 60%).
tempo_df = df.dropna(subset=['freq_hot', 'freq_warm', 'freq_cold']).copy()
TEMPOS = [('freq_hot', 'Hot', '#E45756'), ('freq_warm', 'Warm', ORANGE), ('freq_cold', 'Cold', BLUE)]

fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
for ax, (col, name, color) in zip(axes, TEMPOS):
    pct = tempo_df[col] * 100
    bins = pd.qcut(pct, 5, duplicates='drop')
    tiers = (tempo_df.groupby(bins, observed=True)
                     .agg(n=('injured', 'size'),
                          pct_injured=('injured', 'mean'),
                          avg_days=('days_missed', 'mean')))
    tiers['pct_injured'] *= 100
    labels = [f'{max(iv.left, 0):.0f}-{iv.right:.0f}%' for iv in tiers.index]
    x = np.arange(len(tiers))

    bars = ax.bar(x, tiers['pct_injured'], color=color, label='% Injured')
    label_bars(ax, bars, '{:.0f}%')
    for xi, n in zip(x, tiers['n']):
        ax.text(xi, 0, f'n={n}', ha='center', va='bottom', color='white', fontsize=8)
    ax.axhline(tempo_df['injured'].mean() * 100, color=GRAY, linestyle='--', label='All pitchers')
    ax.set_xticks(x, labels)
    ax.set_xlabel(f'% of Pitches with {name} Tempo (quintiles)')
    ax.set_title(f'Injury Rate by {name} Tempo Share')

    ax2 = ax.twinx()
    ax2.plot(x, tiers['avg_days'], color='black', marker='o', linewidth=1.5, label='Avg Days Missed')
    for xi, v in zip(x, tiers['avg_days']):
        ax2.annotate(f'{v:.0f}d', (xi, v), xytext=(0, 8), textcoords='offset points',
                     ha='center', fontsize=8)
    ax2.set_ylim(0, 60)
    if col == 'freq_cold':
        ax2.set_ylabel('Avg Days Missed (all pitcher-seasons)')
    else:
        ax2.set_yticklabels([])

    l1, lab1 = ax.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lab1 + lab2, loc='upper left', fontsize=8)

axes[0].set_ylabel('% of Pitcher-Seasons with an IL Stint')
axes[0].set_ylim(0, 70)
plt.tight_layout()
plt.savefig('injury_rate_by_tempo_share.png', dpi=300, bbox_inches='tight')
plt.show()


# %% 6b. Tempo mix: injured vs healthy seasons, and by number of IL stints
tempo_df['il_group'] = pd.cut(tempo_df['IL_stints'], [-1, 0, 1, 99],
                              labels=['0 IL stints', '1 IL stint', '2+ IL stints'])
mix = (tempo_df.groupby('il_group', observed=True)[['freq_hot', 'freq_warm', 'freq_cold']]
               .mean() * 100)
mix.columns = ['Hot', 'Warm', 'Cold']
n_group = tempo_df['il_group'].value_counts().reindex(mix.index)
print(mix.round(1))

fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(mix))
w = 0.26
for k, (name, color) in enumerate([('Hot', '#E45756'), ('Warm', ORANGE), ('Cold', BLUE)]):
    bars = ax.bar(x + (k - 1) * w, mix[name], w, color=color, label=name)
    label_bars(ax, bars, '{:.1f}%')
ax.set_xticks(x, [f'{g}\n(n={n})' for g, n in zip(mix.index, n_group)])
ax.set_ylabel('Average % of Pitches')
ax.set_ylim(0, mix.values.max() * 1.15)
ax.set_title('Average Tempo Mix by Number of IL Stints')
ax.legend(loc='upper center', ncol=3)
plt.tight_layout()
plt.savefig('tempo_mix_by_il_stints.png', dpi=300, bbox_inches='tight')
plt.show()


# %% 7. Innings pitched by year: total (bars), average per pitcher and season leader (lines)
ip_by_year = (df.groupby('year', as_index=False)
                .agg(total_innings=('innings', 'sum'),
                     avg_innings=('innings', 'mean'),
                     pitchers=('innings', 'size'))
                .sort_values('year'))

# Innings leader each year (pitcher with the most innings)
leaders = (df.loc[df.groupby('year')['innings'].idxmax(), ['year', 'player_name', 'innings']]
             .rename(columns={'player_name': 'leader', 'innings': 'max_innings'}))
leaders['leader_last'] = leaders['leader'].str.split(',').str[0]
ip_by_year = ip_by_year.merge(leaders, on='year')
print(ip_by_year[['year', 'leader', 'max_innings']].round(1).to_string(index=False))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), sharex=True,
                               gridspec_kw={'height_ratios': [1, 1.3]})

# Top: total innings each year
ax1.bar(ip_by_year['year'], ip_by_year['total_innings'], color=BLUE)
ax1.set_ylabel('Total Innings Pitched')
ax1.set_title('Total Innings Pitched per Year')
ax1.set_ylim(0, ip_by_year['total_innings'].max() * 1.15)
for x, y in zip(ip_by_year['year'], ip_by_year['total_innings']):
    ax1.text(x, y, f'{y:,.0f}', ha='center', va='bottom', fontsize=8)

# Bottom: average innings per pitcher and the season leader
ax2.plot(ip_by_year['year'], ip_by_year['max_innings'], color='#54A24B', marker='s',
         linewidth=2, label='Most Innings by One Pitcher')
for x, v, name in zip(ip_by_year['year'], ip_by_year['max_innings'], ip_by_year['leader_last']):
    ax2.annotate(f'{v:.0f}\n{name}', (x, v), xytext=(0, 8), textcoords='offset points',
                 ha='center', color='#54A24B', fontsize=8, fontweight='bold')

ax2.plot(ip_by_year['year'], ip_by_year['avg_innings'], color=ORANGE, marker='o',
         linewidth=2, label='Avg Innings per Pitcher')
for x, v in zip(ip_by_year['year'], ip_by_year['avg_innings']):
    ax2.annotate(f'{v:.0f}', (x, v), xytext=(0, -15), textcoords='offset points',
                 ha='center', color=ORANGE, fontsize=9, fontweight='bold')

ax2.set_ylabel('Innings per Pitcher')
ax2.set_ylim(0, ip_by_year['max_innings'].max() * 1.2)
ax2.set_xlabel('Year')
ax2.set_xticks(ip_by_year['year'])
ax2.tick_params(axis='x', rotation=45)
ax2.set_title('Average Innings per Pitcher and Season Innings Leader')
ax2.legend(loc='lower left')

plt.tight_layout()
plt.savefig('innings_pitched_by_year.png', dpi=300, bbox_inches='tight')
plt.show()


# %% 8. Number of pitchers reaching innings thresholds each year
IP_THRESHOLDS = [100, 150, 180, 200]   # edit to try other cut points
TH_COLORS = [BLUE, ORANGE, '#54A24B', '#E45756']

counts = pd.DataFrame({f'{t}+ IP': df[df['innings'] >= t].groupby('year').size()
                       for t in IP_THRESHOLDS}).reindex(sorted(df['year'].unique()), fill_value=0)
counts = counts.fillna(0).astype(int)
print(counts)

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(counts))
w = 0.8 / len(IP_THRESHOLDS)
for k, (col, color) in enumerate(zip(counts.columns, TH_COLORS)):
    bars = ax.bar(x + (k - (len(IP_THRESHOLDS) - 1) / 2) * w, counts[col], w, color=color, label=col)
    label_bars(ax, bars, '{:.0f}')
ax.set_xticks(x, counts.index)
ax.tick_params(axis='x', rotation=45)
ax.set_xlabel('Year')
ax.set_ylabel('Number of Pitchers')
ax.set_ylim(0, counts.values.max() * 1.15)
ax.set_title('Pitchers Reaching Innings Thresholds per Year')
ax.legend(title='Innings Pitched', loc='upper right', ncol=len(IP_THRESHOLDS))
plt.tight_layout()
plt.savefig('pitchers_over_ip_thresholds.png', dpi=300, bbox_inches='tight')
plt.show()


# %% 9a. Velocity, spin and results over the years
stats = ['k_percent', 'bb_percent', 'groundballs_percent']
stat_names = {'k_percent': 'K%', 'bb_percent': 'BB%', 'groundballs_percent': 'GB%'}
stat_colors = {'k_percent': '#54A24B', 'bb_percent': '#E45756', 'groundballs_percent': '#B279A2'}

by_year = (vel_df.groupby('year', as_index=False)
                 [['fastball_avg_speed', 'fastball_avg_spin'] + stats].mean())
print(by_year.round(1).to_string(index=False))

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 13), sharex=True)

# Top: velocity
ax1.plot(by_year['year'], by_year['fastball_avg_speed'], color=BLUE, marker='o', linewidth=2)
for x, v in zip(by_year['year'], by_year['fastball_avg_speed']):
    ax1.annotate(f'{v:.1f}', (x, v), xytext=(0, 8), textcoords='offset points',
                 ha='center', color=BLUE, fontsize=9)
ax1.set_ylabel('Avg Fastball Velocity (mph)')
ax1.set_ylim(by_year['fastball_avg_speed'].min() - 0.5, by_year['fastball_avg_speed'].max() + 0.5)
ax1.set_title('Average Fastball Velocity per Year')

# Middle: spin
ax2.plot(by_year['year'], by_year['fastball_avg_spin'], color=ORANGE, marker='s', linewidth=2)
for x, v in zip(by_year['year'], by_year['fastball_avg_spin']):
    ax2.annotate(f'{v:.0f}', (x, v), xytext=(0, 8), textcoords='offset points',
                 ha='center', color=ORANGE, fontsize=9)
ax2.set_ylabel('Avg Fastball Spin (rpm)')
ax2.set_ylim(by_year['fastball_avg_spin'].min() - 30, by_year['fastball_avg_spin'].max() + 40)
ax2.set_title('Average Fastball Spin Rate per Year')

# Bottom: K%, BB%, GB%
for s in stats:
    ax3.plot(by_year['year'], by_year[s], color=stat_colors[s], marker='o', linewidth=2,
             label=stat_names[s])
    for x, v in zip(by_year['year'], by_year[s]):
        ax3.annotate(f'{v:.1f}', (x, v), xytext=(0, 7), textcoords='offset points',
                     ha='center', color=stat_colors[s], fontsize=8)
ax3.set_ylabel('Average Rate (%)')
ax3.set_ylim(0, by_year[stats].max().max() * 1.12)
ax3.set_xlabel('Year')
ax3.set_xticks(by_year['year'])
ax3.tick_params(axis='x', rotation=45)
ax3.legend(loc='center', bbox_to_anchor=(0.5, 0.65), ncol=3)
ax3.set_title('Strikeout, Walk and Groundball Rates per Year')

plt.tight_layout()
plt.savefig('velocity_spin_results_by_year.png', dpi=300, bbox_inches='tight')
plt.show()


# %% 9b. Why velocity and spin work: K%, BB% and GB% at each velocity and spin tier
fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
for ax, col, xlabel in [(axes[0], 'vel_bin', 'Fastball Velocity (mph)'),
                        (axes[1], 'spin_bin', 'Fastball Spin Rate (rpm)')]:
    tier = vel_df.groupby(col, observed=False)[stats].mean()
    n = vel_df.groupby(col, observed=False).size()
    x = np.arange(len(tier))
    w = 0.27
    for k, s in enumerate(stats):
        bars = ax.bar(x + (k - 1) * w, tier[s], w, color=stat_colors[s], label=stat_names[s])
        label_bars(ax, bars, '{:.1f}')
    ax.set_xticks(x, [f'{t}\n(n={c})' for t, c in zip(tier.index, n)])
    ax.set_xlabel(xlabel)
    ax.legend(loc='upper left', ncol=3)
axes[0].set_ylabel('Average Rate (%)')
axes[0].set_ylim(0, 55)
axes[0].set_title('K%, BB% and GB% by Velocity Tier')
axes[1].set_title('K%, BB% and GB% by Spin Rate Tier')
plt.tight_layout()
plt.savefig('results_by_velocity_and_spin_tier.png', dpi=300, bbox_inches='tight')
plt.show()


# %% 10. IL stints per year (major vs minor) with fastball velocity and spin
# Replaces the old "IL Stints per Year and Avg Fastball Speed" chart in Project.ipynb.
# major = 60-day IL stints, minor = 10-day / 15-day IL stints
def place_in_band(values, low, high, pad=0.15):
    """Axis limits that draw `values` between fractions `low` and `high` of the plot height,
    so each line gets its own strip above the bars instead of crossing them."""
    vmin, vmax = values.min(), values.max()
    span = (vmax - vmin) * (1 + pad) or 1
    vmin -= span * pad / 2
    per_frac = span / (high - low)
    return vmin - low * per_frac, vmin - low * per_frac + per_frac


def plot_il_velo_spin(data, title, filename):
    il_split = (data.groupby('year', as_index=False)
                  .agg(major=('major_IL_stints', 'sum'),
                       minor=('minor_IL_stints', 'sum'),
                       avg_velo=('fastball_avg_speed', 'mean'),
                       avg_spin=('fastball_avg_spin', 'mean'))
                  .sort_values('year'))
    il_split['total'] = il_split['major'] + il_split['minor']


    fig, ax1 = plt.subplots(figsize=(12, 7.5))

    # Bars: minor + major stacked, totals on top
    ax1.bar(il_split['year'], il_split['minor'], color='#4C78A8', label='Minor IL Stints (10/15-Day)')
    ax1.bar(il_split['year'], il_split['major'], bottom=il_split['minor'], color='#E45756',
            label='Major IL Stints (60-Day)')
    for x, mi, ma, t in zip(il_split['year'], il_split['minor'], il_split['major'], il_split['total']):
        ax1.text(x, mi / 2, f'{mi:.0f}', ha='center', va='center', color='white', fontsize=8)
        ax1.text(x, mi + ma / 2, f'{ma:.0f}', ha='center', va='center', color='white', fontsize=8)
        ax1.text(x, t, f'{t:.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax1.set_ylabel('IL Stints')
    ax1.set_xlabel('Year')
    ax1.set_xticks(il_split['year'])
    ax1.tick_params(axis='x', rotation=45)
    ax1.set_ylim(0, il_split['total'].max() / 0.55)   # bars use the bottom ~55% of the chart

    # Velocity line (right axis), drawn in the band above the bars
    ax2 = ax1.twinx()
    ax2.plot(il_split['year'], il_split['avg_velo'], color='#F58518', marker='o', linewidth=2,
             label='Avg Fastball Speed')
    for x, v in zip(il_split['year'], il_split['avg_velo']):
        ax2.annotate(f'{v:.1f}', (x, v), xytext=(0, 7), textcoords='offset points',
                     ha='center', color='#F58518', fontsize=8, fontweight='bold')
    ax2.set_ylim(*place_in_band(il_split['avg_velo'], 0.60, 0.76))
    ax2.set_ylabel('Avg Fastball Speed (mph)', color='#F58518')
    ax2.tick_params(axis='y', colors='#F58518')

    # Spin line (second right axis, offset outward), drawn in the top band
    ax3 = ax1.twinx()
    ax3.spines['right'].set_position(('outward', 60))
    ax3.plot(il_split['year'], il_split['avg_spin'], color='#54A24B', marker='s', linewidth=2,
             label='Avg Fastball Spin')
    for x, v in zip(il_split['year'], il_split['avg_spin']):
        ax3.annotate(f'{v:.0f}', (x, v), xytext=(0, 7), textcoords='offset points',
                     ha='center', color='#54A24B', fontsize=8, fontweight='bold')
    ax3.set_ylim(*place_in_band(il_split['avg_spin'], 0.81, 0.95))
    ax3.set_ylabel('Avg Fastball Spin (rpm)', color='#54A24B')
    ax3.tick_params(axis='y', colors='#54A24B')

    handles, labels = [], []
    for a in (ax1, ax2, ax3):
        h, l = a.get_legend_handles_labels()
        handles += h
        labels += l
    ax1.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=9)

    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()


# All IL stints (uses the untouched copy)
plot_il_velo_spin(df_all, 'IL Stints per Year (Major vs Minor) with Avg Fastball Speed and Spin',
                  'il_stints_and_velocity.png')


# %% 11. Same chart, pitching-related injuries only
plot_il_velo_spin(df, 'Pitching-Related IL Stints per Year (excludes illness, COVID-19, '
                      'concussion, etc.)\nwith Avg Fastball Speed and Spin',
                  'il_stints_and_velocity_pitching_only.png')
