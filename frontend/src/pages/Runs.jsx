import React from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { ci, num, pct, useApi } from '../api.js'
import ExportBundleModal from '../ExportBundleModal.jsx'
import TrainingCharts from '../TrainingCharts.jsx'
import { Badge, KV, Load, ModelBadge, Page, Table } from '../ui.jsx'

const fin = (r) => (r.finished == null ? <Badge>không rõ</Badge> : r.finished ? <Badge kind="ok">xong</Badge> : <Badge kind="warn">chưa xong</Badge>)

export function Runs() {
  const st = useApi('/runs')
  const nav = useNavigate()
  return (
    <Page title="Training" sub="Các lần train trong outputs/. Số liệu step, thời gian, VRAM, loss lấy từ results/train_*.json (nếu có).">
      <Load state={st}>{(rows) => (
        <Table rows={rows} onRow={(r) => nav(`/runs/${r.id}`)} cols={[
          { h: 'Run', r: (r) => <code>{r.id}</code> },
          { h: 'Loại', r: (r) => <ModelBadge t={r.model_type} /> },
          { h: 'Dataset', r: (r) => <code>{r.dataset_id || '—'}</code> },
          { h: 'Trạng thái', r: fin },
          { h: 'Step', n: true, r: (r) => num(r.steps) },
          { h: 'Batch', n: true, r: (r) => r.batch_size ?? '—' },
          { h: 'Giờ', n: true, r: (r) => (r.wall_hours != null ? r.wall_hours.toFixed(2) : '—') },
          { h: 'VRAM đỉnh (GB)', n: true, r: (r) => r.peak_mem_gb ?? '—' },
          { h: 'Loss cuối', n: true, r: (r) => r.final_loss ?? '—' },
          { h: 'Checkpoint', n: true, r: (r) => r.checkpoints.length },
        ]} />
      )}</Load>
    </Page>
  )
}

export function RunDetail() {
  const { id } = useParams()
  const st = useApi(`/runs/${id}`)
  const metrics = useApi(`/runs/${id}/metrics`)
  const [exportModel, setExportModel] = React.useState(null)
  return (
    <Load state={st}>{(r) => {
      const finalModel = r.models.find((m) => m.status === 'final') || r.models[r.models.length - 1]
      return (
      <Page crumb={<Link to="/runs">Training</Link>} title={r.id}
        sub={r.command ? undefined : 'Không có file tóm tắt results/train_*.json cho lần train này.'}
        actions={finalModel && (
          <button className="btn primary" onClick={() => setExportModel(finalModel)}>
            📦 Export Bundle ({finalModel.checkpoint || 'final'})
          </button>
        )}>
        <div className="panel">
          <KV items={[
            ['Loại model', <ModelBadge t={r.model_type} />],
            ['Dataset', r.dataset_id ? <Link to={`/datasets/${r.dataset_id}`}><code>{r.dataset_id}</code></Link> : null],
            ['Khởi tạo', r.init], ['Trạng thái', fin(r)],
            ['Step / Batch', `${num(r.steps)} / ${r.batch_size ?? '—'}`],
            ['Thời gian', r.wall_hours != null ? `${r.wall_hours} giờ` : null],
            ['VRAM đỉnh (log)', r.peak_mem_gb != null ? `${r.peak_mem_gb} GB` : null],
            ['Loss đầu → cuối (TB 5 log cuối)', r.loss_first != null || r.final_loss != null ? `${r.loss_first ?? '—'} → ${r.final_loss ?? '—'}` : null],
            ['Checkpoint', r.checkpoints.length ? r.checkpoints.join(', ') : 'không có trong outputs/'],
            ['Tóm tắt', r.source && <code>{r.source}</code>],
            ['Log', r.log && <code>{r.log}</code>],
          ]} />
        </div>

        <h2>Đồ thị huấn luyện (Loss · Mức giảm loss · Gradient Norm · LR)</h2>
        <Load state={metrics}>{(m) => <TrainingCharts data={m} />}</Load>

        <h2>Checkpoint ({r.models.length})</h2>
        <Table empty="Không có checkpoint" rows={r.models} cols={[
          { h: 'Model', r: (m) => <Link to={`/model?id=${encodeURIComponent(m.id)}`}><code>{m.id}</code></Link> },
          { h: 'Bản', r: (m) => <Badge kind={m.status === 'final' ? 'ok' : ''}>{m.status === 'final' ? 'cuối' : 'trung gian'}</Badge> },
          { h: 'State/Action', n: true, r: (m) => `${m.state_dim}/${m.action_dim}` },
          { h: 'Chunk / n_action_steps', n: true, r: (m) => `${m.chunk_size ?? '—'} / ${m.n_action_steps ?? '—'}` },
          { h: '', r: (m) => (
            <button className="btn sm primary" onClick={() => setExportModel(m)}>
              📦 Export Bundle
            </button>
          ) },
        ]} />

        <h2>Kết quả eval của run này ({r.evals.length})</h2>
        <Table empty="Chưa có eval" rows={r.evals} cols={[
          { h: 'Tag', r: (e) => <code>{e.tag}</code> }, { h: 'Loại', r: (e) => <Badge>{e.kind}</Badge> },
          { h: 'Điều kiện', r: (e) => (e.level ? `L${e.level} · ${e.split}` : '—') },
          { h: 'exec', n: true, r: (e) => e.exec_steps ?? '—' },
          { h: 'Thành công', n: true, r: (e) => `${e.k}/${e.n} = ${pct(e.rate)}` },
          { h: 'Wilson 95%', n: true, r: (e) => ci(e.lo, e.hi) },
        ]} />
        {exportModel && <ExportBundleModal model={exportModel} onClose={() => setExportModel(null)} />}
      </Page>
      )
    }}</Load>
  )
}
