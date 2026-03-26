import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import plotly.graph_objects as go
import time

def simulate_diffusion(D, t, r0, n_co, n_cl, grid_size=100, num_pixels=500):
    """
    拡散方程式を解き、モスキート法における屈折率分布をシミュレーションする
    D: 拡散係数 (um^2/s)
    t: 拡散時間 (s)
    r0: 初期コア半径 (um)
    n_co: コアモノマーの屈折率
    n_cl: クラッドモノマーの屈折率
    grid_size: 計算領域の片側のサイズ (um), つまり -grid_size から +grid_size
    num_pixels: 計算領域のピクセル数（片側）
    """
    x = np.linspace(-grid_size, grid_size, num_pixels * 2)
    y = np.linspace(-grid_size, grid_size, num_pixels * 2)
    X, Y = np.meshgrid(x, y)
    
    R = np.sqrt(X**2 + Y**2)
    C0 = np.zeros_like(R)
    C0[R <= r0] = 1.0
    
    dx = x[1] - x[0]
    
    if t > 0 and D > 0:
        sigma_um = np.sqrt(2 * D * t)
        sigma_px = sigma_um / dx
        C_t = gaussian_filter(C0, sigma=sigma_px, mode='constant', cval=0.0)
    else:
        C_t = C0
        
    n_t = n_cl + C_t * (n_co - n_cl)
    return x, y, n_t, C_t

def main():
    st.set_page_config(page_title="モスキート法 拡散シミュレータ", layout="wide")
    st.title("Mosquito Method: 屈折率分布形成シミュレータ")
    st.markdown("慶應義塾大学 石榑研「モスキート法」における、コア・クラッド液相モノマー間の熱拡散プロセスをシミュレーションします。")

    st.sidebar.header("シミュレーションパラメータ")
    
    n_co = st.sidebar.number_input("コア材 屈折率 (未硬化)", value=1.550, step=0.001, format="%.3f")
    n_cl = st.sidebar.number_input("クラッド材 屈折率 (未硬化)", value=1.530, step=0.001, format="%.3f")
    r0 = st.sidebar.slider("初期コア半径 r0 (μm)", min_value=1.0, max_value=50.0, value=25.0, step=1.0)
    
    D = st.sidebar.slider("拡散係数 D (μm²/s)", min_value=0.1, max_value=50.0, value=5.0, step=0.1)
    t_target = st.sidebar.slider("目標の拡散時間 t (s)", min_value=0.0, max_value=120.0, value=10.0, step=1.0)
    
    play_anim = st.sidebar.button("経過アニメーション再生 ⏯")
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("**計算条件**")
    grid_size = st.sidebar.number_input("計算領域サイズ (±μm)", value=100)
    
    st.write("### 計算結果")
    
    plot_placeholder = st.empty()
    
    def render_plots(current_t):
        with plot_placeholder.container():
            x, y, n_t, C_t = simulate_diffusion(D, current_t, r0, n_co, n_cl, grid_size=grid_size)
            y_margin = (n_co - n_cl) * 0.1
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader(f"2D 屈折率プロファイル (t = {current_t:.1f} s)")
                fig1, ax1 = plt.subplots(figsize=(6, 5))
                # カラーバーの色域を固定し、アニメーション中のチラつきを抑える
                c = ax1.imshow(n_t, extent=[-grid_size, grid_size, -grid_size, grid_size], 
                               origin='lower', vmin=n_cl, vmax=n_co, cmap='jet')
                ax1.set_xlabel("x (μm)")
                ax1.set_ylabel("y (μm)")
                plt.colorbar(c, ax=ax1, label="Refractive Index")
                circle = plt.Circle((0, 0), r0, color='white', fill=False, linestyle='--', alpha=0.5)
                ax1.add_patch(circle)
                st.pyplot(fig1)
                plt.close(fig1)

            with col2:
                st.subheader(f"1D 断面プロファイル (y=0, t = {current_t:.1f} s)")
                center_idx = len(y) // 2
                
                fig2, ax2 = plt.subplots(figsize=(6, 5))
                ax2.plot(x, n_t[center_idx, :], label=f"t = {current_t:.1f} s", color='blue')
                
                _, _, n_0, _ = simulate_diffusion(D, 0, r0, n_co, n_cl, grid_size=grid_size)
                ax2.plot(x, n_0[center_idx, :], label="t = 0 s (Initial)", color='red', linestyle='--')
                
                ax2.set_xlabel("x (μm)")
                ax2.set_ylabel("Refractive Index")
                ax2.set_xlim([-grid_size, grid_size])
                ax2.set_ylim([n_cl - y_margin, n_co + y_margin])
                
                ax2.legend()
                ax2.grid(True, alpha=0.3)
                st.pyplot(fig2)
                plt.close(fig2)

            st.markdown("---")
            st.subheader("3D 屈折率プロファイル (Interactive)")
            
            step = max(1, len(x) // 100)
            x_3d = x[::step]
            y_3d = y[::step]
            n_t_3d = n_t[::step, ::step]
            
            fig3 = go.Figure(data=[go.Surface(z=n_t_3d, x=x_3d, y=y_3d, colorscale='Jet', cmin=n_cl, cmax=n_co)])
            fig3.update_layout(
                title=f"Refractive Index Surface (t = {current_t:.1f} s)",
                autosize=True,
                width=800, height=600,
                margin=dict(l=65, r=50, b=65, t=90),
                scene=dict(
                    xaxis_title='x (μm)',
                    yaxis_title='y (μm)',
                    zaxis_title='Refractive Index',
                    zaxis=dict(range=[n_cl - y_margin, n_co + y_margin])
                )
            )
            st.plotly_chart(fig3, use_container_width=True)
            
    if play_anim and t_target > 0:
        steps = 20
        # 0からt_targetまでアニメーション描画
        for step_i in range(steps + 1):
            current_t = (t_target / steps) * step_i
            render_plots(current_t)
            time.sleep(0.05)
    else:
        # 通常描画
        render_plots(t_target)

    st.markdown("---")
    st.markdown("""
    **✅ 解説**
    - 点線（赤）は初期のステップインデックス（SI）型の分布を示します。
    - 実線（青）は拡散後のグレーデッドインデックス（GI）型の分布を示します。
    - **アニメーション再生** ボタンを押すと、t=0から設定した時間にかけて、急峻な境界がなだらかに拡散していく様子を連続的に観察できます。
    """)

if __name__ == "__main__":
    main()
