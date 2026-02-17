import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import funcs as f

S0 = 100
K = 100
r = 0.05
sigma = 0.2
T = 1.0
steps = 252
n_paths = 1000

t, paths = f.simulate_gbm_paths(S0, r, sigma, T, steps, n_paths)

carlo_call = f.monte_carlo_option_price(paths, K, r, T, option_type='call')
carlo_put = f.monte_carlo_option_price(paths, K, r, T, option_type='put')

scholes_call = f.black_scholes_price(S0, K, r, sigma, T, option_type='call')
scholes_put = f.black_scholes_price(S0, K, r, sigma, T, option_type='put')

call_diff = carlo_call - scholes_call
put_diff = carlo_put - scholes_put

df_prices = pd.DataFrame({
    'Method': ['Monte Carlo', 'Black-Scholes'],
    'Call Price': [carlo_call, scholes_call],
    'Put Price': [carlo_put, scholes_put]
})

fig, ax = plt.subplots(figsize=(10, 6))
ax.set_title('Monte Carlo Stock Price Simulation', fontsize=16, color='white')
ax.set_xlabel('Time (years)')
ax.set_ylabel('Stock Price')

params_text = f"Strike: {K}\nVolatility: {sigma}\nRisk-free rate: {r}\nT: {T}"
param_box = ax.text(0.02, 0.95, params_text, transform=ax.transAxes, fontsize=12, color='white', va='top', bbox=dict(facecolor='#333333', alpha=0.7))

price_box = ax.text(0.98, 0.95, '', transform=ax.transAxes, fontsize=12, color='white', va='top', ha='right', bbox=dict(facecolor='#333333', alpha=0.7))

lines = [ax.plot([], [], lw=1, alpha=0.5)[0] for _ in range(20)]

ax.set_xlim(0, T)
ax.set_ylim(np.min(paths), np.max(paths))

def animate(i):
    for j, line in enumerate(lines):
        line.set_data(t[:i], paths[j, :i])
    price_box.set_text(f"MC Call: {carlo_call:.4f}\nBS Call: {scholes_call:.4f}\nDiff: {call_diff:.4f}\n\nMC Put: {carlo_put:.4f}\nBS Put: {scholes_put:.4f}\nDiff: {put_diff:.4f}")
    return lines + [price_box]

ani = animation.FuncAnimation(fig, animate, frames=steps+1, interval=20, blit=True)

plt.tight_layout()
plt.show()

print("\nOption Price Comparison:")
print(df_prices.to_string(index=False))
print(f"\nCall Price Difference (MC - BS): {call_diff:.4f}")
print(f"Put Price Difference (MC - BS): {put_diff:.4f}")