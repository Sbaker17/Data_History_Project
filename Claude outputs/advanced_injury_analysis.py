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
