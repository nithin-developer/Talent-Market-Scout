export interface HiringRequestPayload {
  role: string
  location: string
  country?: string
  seniority?: string
  work_mode?: string
  currency?: string
}

export interface EmployerCount {
  name: string
  posting_count: number
}

export interface DemandAndVolume {
  total_postings: number
  unique_employers: number
  postings_last_7_days: number
  postings_last_30_days: number
  top_employers: EmployerCount[]
}

export interface CompensationAnalysis {
  salary_available: boolean
  disclosed_count: number
  disclosure_rate: number
  currency: string | null
  period: 'year' | 'month' | null
  minimum: number | null
  p25: number | null
  median: number | null
  p75: number | null
  maximum: number | null
}

export interface SkillFrequency {
  skill: string
  count: number
  percentage: number
  category: 'required' | 'preferred' | 'general'
}

export interface Insight {
  finding: string
  confidence: 'High' | 'Medium' | 'Low'
  supporting_postings: number
  explanation: string
}

export interface SalaryBand {
  currency: string
  period: 'year' | 'month'
  minimum: number | null
  median: number | null
  maximum: number | null
}

export interface Recommendations {
  suggested_job_title: string
  salary_band: SalaryBand
  priority_skills: string[]
}

export interface HiringOutlook {
  classification: 'Favourable' | 'Competitive' | 'Hard to fill'
  reason: string
}

export interface RunNotes {
  run_id: string
  timestamp: string
  questions_asked: string[]
  answers_received: Record<string, string>
  postings_analyzed: number
  assumptions: string[]
  limitations: string[]
}

export interface MarketBrief {
  role: string
  location: string
  summary: string
  demand_and_volume: DemandAndVolume
  compensation: CompensationAnalysis
  skills: SkillFrequency[]
  insights: Insight[]
  recommendations: Recommendations
  hiring_outlook: HiringOutlook
  run_notes: RunNotes
}

export interface InterruptPayload {
  type?: string
  questions?: string[]
  missing_information?: string[]
  original_request?: Record<string, string>
}

export interface AnalysisStatusResponse {
  run_id: string
  status: 'interrupted' | 'completed' | 'failed'
  interrupt_payload: InterruptPayload | null
  market_brief: MarketBrief | null
  errors: string[]
  run_notes: string[]
  report_paths: [string, string] | null
}

export interface HealthResponse {
  status: 'ok'
  model: string
  app_env: string
}
