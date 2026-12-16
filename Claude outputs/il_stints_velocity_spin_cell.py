# Replacement for the IL stints + velocity cell in Project.ipynb
# Needs only df (loaded from MLB_Starters_And_Injuries.csv), np and plt.

# Replaces the old "IL Stints per Year and Avg Fastball Speed" chart in Project.ipynb.
# major = 60-day IL stints, minor = 10-day / 15-day IL stints
il_split = (df.groupby('year', as_index=False)
              .agg(major=('major_IL_stints', 'sum'),
                   minor=('minor_IL_stints', 'sum'),
                   avg_velo=('fastball_avg_speed', 'mean'),
                   avg_spin=('fastball_avg_spin', 'mean'))
              .sort_values('year'))
il_split['total'] = il_split['major'] + il_split['minor']


def place_in_band(values, low, high, pad=0.15):
    """Axis limits that draw `values` between fractions `low` and `high` of the plot height,
    so each line gets its own strip above the bars instead of crossing them."""
    vmin, vmax = values.min(), values.max()
    span = (vmax - vmin) * (1 + pad) or 1
    vmin -= span * pad / 2
    per_frac = span / (high - low)
    return vmin - low * per_frac, vmin - low * per_frac + per_frac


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

plt.title('IL Stints per Year (Major vs Minor) with Avg Fastball Speed and Spin')
plt.tight_layout()
plt.savefig('il_stints_and_velocity.png', dpi=300, bbox_inches='tight')
plt.show()
