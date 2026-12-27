import { ArchitectureDiagram } from './ArchitectureDiagram'
import { FormatGuide, RecordPreview } from './DataPanels'
import type { Panel } from '../../api'
import { LrSchedule } from './LossCurve'
import { ReportPanels } from './ReportPanels'
import { ParametersPanel } from './ParametersPanel'
import { TablePanel } from './TablePanel'

export function GuidePanels({ panels, projectId, stepId }: { panels: Panel[]; projectId: string; stepId: string }) {
  return (
    <div className="guide-panels">
      {panels.map((p, i) => {
        if (p.type === 'format_guide') return <FormatGuide key={i} panel={p} />
        if (p.type === 'record_preview') return <RecordPreview key={i} panel={p} />
        if (p.type === 'lr_schedule') return <LrSchedule key={i} title={p.title} help={p.help} data={p.data} />
        if (p.type === 'architecture') return <ArchitectureDiagram key={i} title={p.title} help={p.help} data={p.data} />
        if (p.type === 'parameters') return <ParametersPanel key={i} title={p.title} help={p.help} data={p.data} />
        if (p.type === 'table') return <TablePanel key={i} title={p.title} help={p.help} data={p.data} />
        return <ReportPanels key={i} panels={[p]} projectId={projectId} stepId={stepId} /> // any other panel, drawn as in results
      })}
    </div>
  )
}
