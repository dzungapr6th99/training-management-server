import React from 'react'
import {
  Area, AreaChart, CartesianGrid, ComposedChart, Legend, Line, LineChart, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis,
} from 'recharts'
import { api, num } from './api.js'
import { Badge } from './ui.jsx'

const fmtX = (axis) => (v) => {
  if (v == null) return ''
  if (axis === 'step') return v >= 1000 ? `${+(v / 1000).toFixed(1)}K` : String(v)
  if (axis === 'epoch') return Number(v).toFixed(2)
  return v >= 1000 ? `${+(v / 1000).toFixed(1)}K` : String(Math.round(v * 10) / 10)
}

const axisLabel = { episode: 'Episode đã học', step: 'Step', epoch: 'Epoch' }

function ChartBox({ title, sub, right, emptyText, hasData, children }) {
  return (
    <div className="panel" style={{ padding: '12px 14px', position: 'relative' }}>
      <div style={{ display: 'flex', alignItems: 'baseline', gap: 8, marginBottom: 6 }}>
        <b style={{ fontSize: 13.5 }}>{title}</b>
        {sub && <span className="muted small">{sub}</span>}
        <span style={{ flex: 1 }} />
        {right}
      </div>
      <div style={{ height: 210, position: 'relative' }}>
        {children}
        {!hasData && (
          <div style={{
            position: 'absolute', inset: 0, display: 'grid', placeItems: 'center',
            pointerEvents: 'none', color: 'var(--muted)', fontSize: 12.5, textAlign: 'center', padding: 16,
          }}>
            <span style={{ background: 'color-mix(in srgb, var(--panel) 88%, transparent)', padding: '6px 12px', borderRadius: 8, border: '1px dashed var(--line)' }}>
              {emptyText}
            </span>
          </div>
        )}
      </div>
    </div>
  )
}

export function LiveGpuChart({ active = true, gpuId = null }) {
  const [samples, setSamples] = React.useState([])
  const [latest, setLatest] = React.useState(null)
  const [gpus, setGpus] = React.useState([])
  const [selectedGpu, setSelectedGpu] = React.useState(gpuId || '')

  React.useEffect(() => {
    if (gpuId != null) setSelectedGpu(String(gpuId).split(',')[0])
  }, [gpuId])

  React.useEffect(() => {
    setSamples([])
  }, [selectedGpu])

  React.useEffect(() => {
    let stop = false
    const poll = async () => {
      try {
        const q = selectedGpu !== '' ? `?gpu=${encodeURIComponent(selectedGpu)}` : ''
        const r = await api(`/gpu-live${q}`)
        if (!stop) {
          if (r?.gpus) setGpus(r.gpus)
          if (r?.gpu) {
            setLatest(r.gpu)
            setSamples((prev) => [...prev.slice(-59), {
              ts: r.ts,
              vram: r.gpu.used_gib,
              util: r.gpu.util_pct,
              temp: r.gpu.temp_c,
              power: r.gpu.power_w,
            }])
          }
        }
      } catch { /* ignore */ }
    }
    poll()
    const t = setInterval(poll, active ? 2000 : 8000)
    return () => { stop = true; clearInterval(t) }
  }, [active, selectedGpu])

  const ttStyle = { background: 'var(--panel)', border: '1px solid var(--line)', borderRadius: 8, fontSize: 12 }
  return (
    <div className="panel" style={{ padding: '12px 14px', marginTop: 12 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap', marginBottom: 6 }}>
        <b style={{ fontSize: 13.5 }}>GPU Realtime Telemetry</b>
        <Badge kind="ok">● LIVE 2s</Badge>
        {gpus.length > 1 && (
          <select value={selectedGpu} onChange={(e) => setSelectedGpu(e.target.value)} style={{ fontSize: 12, padding: '2px 6px' }}>
            <option value="">Tự động (trống nhất)</option>
            {gpus.map((g) => (
              <option key={g.index} value={String(g.index)}>GPU #{g.index} ({g.used_gib}/{g.total_gib}G · {g.util_pct}%)</option>
            ))}
          </select>
        )}
        {latest && (
          <span className="small muted">
            <b>{latest.index != null ? `GPU #${latest.index} · ` : ''}{latest.name}</b> · VRAM: <code>{latest.used_gib} / {latest.total_gib} GiB</code> · Compute: <code>{latest.util_pct}%</code> · Nhiệt độ: <code>{latest.temp_c}°C</code> · Điện: <code>{latest.power_w}W</code>
          </span>
        )}
      </div>
      <div style={{ height: 155 }}>
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={samples} margin={{ left: 0, right: 8, top: 6, bottom: 0 }}>
            <CartesianGrid stroke="var(--line)" strokeDasharray="3 3" />
            <XAxis dataKey="ts" tick={{ fill: 'var(--muted)', fontSize: 11 }} />
            <YAxis yAxisId="vram" domain={[0, latest?.total_gib || 16]} unit="G" tick={{ fill: 'var(--muted)', fontSize: 11 }} width={40} />
            <YAxis yAxisId="util" orientation="right" domain={[0, 100]} unit="%" tick={{ fill: 'var(--muted)', fontSize: 11 }} width={42} />
            <Tooltip contentStyle={ttStyle} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            <Area yAxisId="vram" name="VRAM đang dùng (GiB)" type="monotone" dataKey="vram"
              stroke="var(--c-groot)" fill="var(--c-groot)" fillOpacity={0.16} strokeWidth={2} isAnimationActive={false} />
            <Line yAxisId="util" name="GPU Compute (%)" type="monotone" dataKey="util"
              stroke="var(--ok)" dot={false} strokeWidth={2} isAnimationActive={false} />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

export default function TrainingCharts({ data, live = false, showGpu = false, gpuId = null }) {
  const [xAxisKey, setXAxisKey] = React.useState('episode')
  const [logScale, setLogScale] = React.useState(false)
  const [showRaw, setShowRaw] = React.useState(true)

  const pts = data?.points || []
  const evalPts = data?.eval_points || []
  const s = data?.summary || {}
  const check = data?.policy_check
  const maxSteps = data?.max_steps || 0
  const pctDone = maxSteps > 0 ? Math.min(100, Math.round(((s.current_step || 0) / maxSteps) * 100)) : 0

  const hasLoss = pts.some((p) => p.loss != null)
  const hasTokenAcc = pts.some((p) => p.accuracy != null)
  const hasConv = pts.some((p) => p.convergence != null)
  const hasGrad = pts.some((p) => p.grad_norm != null)
  const hasLr = pts.some((p) => p.lr != null)
  const hasMem = pts.some((p) => p.mem_gb != null)
  const hasEval = evalPts.length > 0

  const accSeries = pts.map((p) => ({
    x: p[xAxisKey] ?? p.step,
    step: p.step,
    episode: p.episode,
    accuracy: p.accuracy,
    convergence: p.convergence,
  }))
  for (const ev of evalPts) {
    accSeries.push({
      x: ev[xAxisKey] ?? ev.episode ?? ev.step ?? 0,
      step: ev.step,
      episode: ev.episode,
      eval_acc: ev.eval_acc,
      eval_label: `${ev.split}: ${ev.eval_acc}% (${ev.k}/${ev.n})`,
    })
  }
  accSeries.sort((a, b) => (a.x ?? 0) - (b.x ?? 0))

  const chartData = pts.length ? pts.map((p) => ({
    ...p,
    x: p[xAxisKey] ?? p.step,
    loss_pos: p.loss > 0 ? p.loss : undefined,
    ema_pos: p.loss_ema > 0 ? p.loss_ema : undefined,
  })) : [{ x: 0 }, { x: 10 }]

  const emptyMsg = live
    ? '⏳ Đang nạp model & chạy những bước đầu… Đồ thị tự vẽ ngay khi có mốc log đầu tiên (step 10)'
    : 'Chưa có điểm đo nào được ghi trong lần chạy này'

  const ttStyle = { background: 'var(--panel)', border: '1px solid var(--line)', borderRadius: 8, fontSize: 12 }
  const labelFmt = (v, payload) => {
    const row = payload?.[0]?.payload
    if (!row || row.step == null) return `${axisLabel[xAxisKey]}: ${v}`
    return `Episode ${row.episode ?? '—'} · Step ${num(row.step)}${row.epoch != null ? ` · Epoch ${row.epoch}` : ''}`
  }

  return (
    <div style={{ marginTop: 12 }}>
      {showGpu && <LiveGpuChart active={live} gpuId={gpuId} />}

      {/* Progress + KPI summary strip */}
      <div className="panel" style={{ padding: '10px 14px', margin: '10px 0' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
          {live && <Badge kind="info">● ĐANG CẬP NHẬT 2.5s</Badge>}
          <span><b>Tiến độ:</b> {num(s.current_step || 0)}{maxSteps ? ` / ${num(maxSteps)} steps (${pctDone}%)` : ' steps'}</span>
          <span><b>Episode đã duyệt:</b> {num(Math.round((s.current_episode || 0) * 10) / 10)}{data?.total_episodes ? ` (dataset ${num(data.total_episodes)} ep)` : ''}</span>
          <span><b>Loss:</b> <code>{s.last_loss ?? '—'}</code>{s.min_loss != null && <span className="muted"> (min <code>{s.min_loss}</code>)</span>}</span>
          {s.last_accuracy != null && <span><b>Train Acc:</b> <Badge kind="ok">{s.last_accuracy}%</Badge></span>}
          {s.best_eval_acc != null && <span><b>Sim Eval:</b> <Badge kind="ok">{s.best_eval_acc}%</Badge></span>}
          {check && (
            <span title="Đo trên khung hình thật, không phải success trong sim. Nghe lệnh khoảng 1: model bỏ qua câu lệnh.">
              <b>Kiểm tra policy:</b>
              {check.heldout && <> sai số ep giữ riêng <code>{check.heldout.error_pct}%</code> ·</>}
              {check.train && <> ep train <code>{check.train.error_pct}%</code></>}
              {check.train?.hold_pct != null && <> · đứng yên <code>{check.train.hold_pct}%</code></>}
              {check.prompt_effect != null && <> · nghe lệnh <code>×{check.prompt_effect}</code></>}
            </span>
          )}
          <span style={{ flex: 1 }} />
          <div style={{ display: 'flex', gap: 4, alignItems: 'center' }}>
            <span className="muted small">Trục ngang:</span>
            {['episode', 'step', 'epoch'].map((k) => (
              <button key={k} type="button" className={'btn sm' + (xAxisKey === k ? ' primary' : '')}
                onClick={() => setXAxisKey(k)}>
                {k === 'episode' ? 'Episode' : k === 'step' ? 'Step' : 'Epoch'}
              </button>
            ))}
          </div>
        </div>
        {maxSteps > 0 && (
          <div className="bar" style={{ marginTop: 8 }}>
            <i style={{ width: `${pctDone}%` }} />
          </div>
        )}
      </div>

      {/* Always-visible 2x2 Training Charts Grid */}
      <div className="grid2">
        {/* 1. Loss Curve */}
        <ChartBox
          title="1. Training Loss"
          sub={`theo ${axisLabel[xAxisKey].toLowerCase()}`}
          hasData={hasLoss}
          emptyText={emptyMsg}
          right={
            <div style={{ display: 'flex', gap: 6 }}>
              <label className="small muted" style={{ cursor: 'pointer' }}>
                <input type="checkbox" checked={showRaw} onChange={(e) => setShowRaw(e.target.checked)} /> raw
              </label>
              <label className="small muted" style={{ cursor: 'pointer' }}>
                <input type="checkbox" checked={logScale} onChange={(e) => setLogScale(e.target.checked)} /> log
              </label>
            </div>
          }>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ left: 0, right: 12, top: 6, bottom: 0 }}>
              <CartesianGrid stroke="var(--line)" strokeDasharray="3 3" />
              <XAxis dataKey="x" type="number" domain={['dataMin', 'dataMax']} tick={{ fill: 'var(--muted)', fontSize: 11 }} tickFormatter={fmtX(xAxisKey)} />
              <YAxis scale={logScale && hasLoss ? 'log' : 'auto'} domain={['auto', 'auto']} tick={{ fill: 'var(--muted)', fontSize: 11 }} width={48} />
              <Tooltip contentStyle={ttStyle} labelFormatter={labelFmt} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              {showRaw && (
                <Line name="Loss (raw)" type="monotone" dataKey={logScale ? 'loss_pos' : 'loss'}
                  stroke="var(--accent)" strokeOpacity={0.35} dot={false} strokeWidth={1.3} isAnimationActive={false} />
              )}
              <Line name="Loss (EMA mượt)" type="monotone" dataKey={logScale ? 'ema_pos' : 'loss_ema'}
                stroke="var(--accent)" dot={false} strokeWidth={2.2} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </ChartBox>

        {/* 2. Accuracy / Eval Success / Convergence (%) */}
        <ChartBox
          title={hasTokenAcc ? '2. Token accuracy (%)' : '2. Mức giảm loss (%)'}
          sub={hasEval ? 'không phải tỉ lệ thành công; chấm = success trong sim' : 'không phải tỉ lệ thành công của robot'}
          hasData={hasTokenAcc || hasEval || hasConv}
          emptyText={emptyMsg}>
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={accSeries.length ? accSeries : chartData} margin={{ left: 0, right: 12, top: 6, bottom: 0 }}>
              <CartesianGrid stroke="var(--line)" strokeDasharray="3 3" />
              <XAxis dataKey="x" type="number" domain={['dataMin', 'dataMax']} tick={{ fill: 'var(--muted)', fontSize: 11 }} tickFormatter={fmtX(xAxisKey)} />
              <YAxis domain={[0, 100]} unit="%" tick={{ fill: 'var(--muted)', fontSize: 11 }} width={48} />
              <Tooltip contentStyle={ttStyle} labelFormatter={labelFmt} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              {hasTokenAcc ? (
                <Line name="Train Accuracy (%)" type="monotone" dataKey="accuracy" connectNulls
                  stroke="var(--ok)" dot={false} strokeWidth={2} isAnimationActive={false} />
              ) : (
                <Line name="Mức giảm loss so với step đầu (%)" type="monotone" dataKey="convergence" connectNulls
                  stroke="var(--c-groot)" dot={false} strokeWidth={2} isAnimationActive={false} />
              )}
              {hasEval && <Scatter name="Sim Eval Success (%)" dataKey="eval_acc" fill="var(--ok)" />}
            </ComposedChart>
          </ResponsiveContainer>
        </ChartBox>

        {/* 3. Gradient Norm */}
        <ChartBox title="3. Gradient Norm" sub="độ ổn định đạo hàm" hasData={hasGrad} emptyText={emptyMsg}>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ left: 0, right: 12, top: 6, bottom: 0 }}>
              <CartesianGrid stroke="var(--line)" strokeDasharray="3 3" />
              <XAxis dataKey="x" type="number" domain={['dataMin', 'dataMax']} tick={{ fill: 'var(--muted)', fontSize: 11 }} tickFormatter={fmtX(xAxisKey)} />
              <YAxis domain={['auto', 'auto']} tick={{ fill: 'var(--muted)', fontSize: 11 }} width={48} />
              <Tooltip contentStyle={ttStyle} labelFormatter={labelFmt} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Line name="grad_norm" type="monotone" dataKey="grad_norm" connectNulls
                stroke="var(--warn)" dot={false} strokeWidth={1.8} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </ChartBox>

        {/* 4. Learning Rate / VRAM */}
        <ChartBox
          title={hasLr || !hasMem ? '4. Learning Rate Schedule' : '4. GPU VRAM logged (GiB)'}
          sub={hasLr || !hasMem ? 'warmup & cosine decay' : 'theo log huấn luyện'}
          hasData={hasLr || hasMem}
          emptyText={emptyMsg}>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ left: 4, right: 12, top: 6, bottom: 0 }}>
              <CartesianGrid stroke="var(--line)" strokeDasharray="3 3" />
              <XAxis dataKey="x" type="number" domain={['dataMin', 'dataMax']} tick={{ fill: 'var(--muted)', fontSize: 11 }} tickFormatter={fmtX(xAxisKey)} />
              <YAxis domain={['auto', 'auto']} tick={{ fill: 'var(--muted)', fontSize: 11 }} width={56}
                tickFormatter={(v) => ((hasLr || !hasMem) && v > 0 && v < 0.01 ? Number(v).toExponential(1) : v)} />
              <Tooltip contentStyle={ttStyle} labelFormatter={labelFmt} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              {hasLr || !hasMem ? (
                <Line name="learning_rate" type="monotone" dataKey="lr" connectNulls
                  stroke="var(--ok)" dot={false} strokeWidth={1.8} isAnimationActive={false} />
              ) : (
                <Line name="VRAM (GiB)" type="monotone" dataKey="mem_gb" connectNulls
                  stroke="var(--c-groot)" dot={false} strokeWidth={1.8} isAnimationActive={false} />
              )}
            </LineChart>
          </ResponsiveContainer>
        </ChartBox>
      </div>
    </div>
  )
}
