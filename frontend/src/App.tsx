import { useEffect, useState } from 'react'
import {
  AlertCircle,
  Briefcase,
  Building2,
  CheckCircle2,
  Compass,
  Download,
  IndianRupee,
  Loader2,
  MapPin,
  MessageSquareWarning,
  Search,
  Sparkles,
  TrendingUp,
} from 'lucide-react'

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Progress } from '@/components/ui/progress'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Separator } from '@/components/ui/separator'
import { Skeleton } from '@/components/ui/skeleton'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { fetchHealth, resumeAnalysis, startAnalysis } from '@/lib/api'
import type {
  AnalysisStatusResponse,
  HealthResponse,
  HiringRequestPayload,
  MarketBrief,
} from '@/types/scout'

const COUNTRIES = [
  { code: 'auto', label: 'Auto-detect' },
  { code: 'in', label: 'India (in)' },
  { code: 'us', label: 'United States (us)' },
  { code: 'gb', label: 'United Kingdom (gb)' },
  { code: 'ca', label: 'Canada (ca)' },
  { code: 'au', label: 'Australia (au)' },
  { code: 'sg', label: 'Singapore (sg)' },
  { code: 'de', label: 'Germany (de)' },
]

function formatMoney(value: number | null | undefined, currency?: string | null): string {
  if (value === null || value === undefined) return 'N/A'
  const formatted = new Intl.NumberFormat('en-US', {
    maximumFractionDigits: 0,
  }).format(value)
  return currency ? `${currency} ${formatted}` : formatted
}

function outlookVariant(
  classification: MarketBrief['hiring_outlook']['classification'],
): 'default' | 'secondary' | 'destructive' {
  if (classification === 'Favourable') return 'default'
  if (classification === 'Competitive') return 'secondary'
  return 'destructive'
}

function confidenceVariant(
  confidence: 'High' | 'Medium' | 'Low',
): 'default' | 'secondary' | 'outline' {
  if (confidence === 'High') return 'default'
  if (confidence === 'Medium') return 'secondary'
  return 'outline'
}

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [healthError, setHealthError] = useState(false)

  const [role, setRole] = useState('')
  const [location, setLocation] = useState('')
  const [country, setCountry] = useState('auto')
  const [seniority, setSeniority] = useState('')
  const [workMode, setWorkMode] = useState('any')
  const [currency, setCurrency] = useState('')

  const [loading, setLoading] = useState(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [runResult, setRunResult] = useState<AnalysisStatusResponse | null>(null)
  const [clarifyInputs, setClarifyInputs] = useState<Record<number, string>>({})

  useEffect(() => {
    fetchHealth()
      .then((h) => {
        setHealth(h)
        setHealthError(false)
      })
      .catch(() => setHealthError(true))
  }, [])

  function applyPreset(preset: 'clear' | 'ambiguous') {
    setErrorMsg(null)
    if (preset === 'clear') {
      setRole('Data Analyst')
      setLocation('Bangalore')
      setCountry('in')
      setSeniority('')
      setWorkMode('any')
      setCurrency('INR')
    } else {
      setRole('Engineer')
      setLocation('Texas')
      setCountry('auto')
      setSeniority('')
      setWorkMode('any')
      setCurrency('')
    }
  }

  async function handleStart(e: React.FormEvent) {
    e.preventDefault()
    if (!role.trim() || !location.trim()) {
      setErrorMsg('Please enter both a hiring role and a location.')
      return
    }
    setLoading(true)
    setErrorMsg(null)
    setClarifyInputs({})

    const payload: HiringRequestPayload = {
      role: role.trim(),
      location: location.trim(),
    }
    if (country !== 'auto') payload.country = country
    if (seniority.trim()) payload.seniority = seniority.trim()
    if (workMode !== 'any') payload.work_mode = workMode
    if (currency.trim()) payload.currency = currency.trim().toUpperCase()

    try {
      const res = await startAnalysis(payload)
      setRunResult(res)
      if (res.status === 'failed') {
        setErrorMsg(res.errors.join(' ') || 'Analysis failed.')
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to reach API.')
    } finally {
      setLoading(false)
    }
  }

  async function handleResume(e: React.FormEvent) {
    e.preventDefault()
    if (!runResult?.run_id || !runResult.interrupt_payload) return

    const questions = runResult.interrupt_payload.questions ?? []
    const missing = runResult.interrupt_payload.missing_information ?? []
    const answers: Record<string, string> = {}

    questions.forEach((_, idx) => {
      const val = (clarifyInputs[idx] ?? '').trim()
      if (!val) return
      const key = missing[idx] ?? `answer_${idx + 1}`
      const lowered = key.toLowerCase()
      if (lowered.includes('role') || lowered.includes('discipline') || lowered.includes('title')) {
        answers.role = val
      } else if (lowered.includes('location') || lowered.includes('city') || lowered.includes('region')) {
        answers.location = val
      } else if (lowered.includes('country')) {
        answers.country = val.toLowerCase()
      } else {
        answers[key] = val
      }
    })

    if (Object.keys(answers).length === 0) {
      setErrorMsg('Please answer at least one clarification question to resume.')
      return
    }

    setLoading(true)
    setErrorMsg(null)
    try {
      const res = await resumeAnalysis(runResult.run_id, answers)
      setRunResult(res)
      setClarifyInputs({})
      if (res.status === 'failed') {
        setErrorMsg(res.errors.join(' ') || 'Resumed analysis failed.')
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to resume analysis.')
    } finally {
      setLoading(false)
    }
  }

  function downloadBriefJson(brief: MarketBrief) {
    const blob = new Blob([JSON.stringify(brief, null, 2)], {
      type: 'application/json',
    })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `market_brief_${brief.role.toLowerCase().replace(/\s+/g, '_')}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  const brief = runResult?.status === 'completed' ? runResult.market_brief : null

  return (
    <div className="min-h-screen bg-background text-foreground">
      {/* Top Navigation / Brand Bar */}
      <header className="sticky top-0 z-30 border-b bg-background/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-primary text-primary-foreground">
              <Compass className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight sm:text-lg">
                Joveo Talent Market Scout
              </h1>
              <p className="text-xs text-muted-foreground">
                LangGraph HITL · NVIDIA NIM · Adzuna Real-Time Market Intelligence
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {health ? (
              <Badge variant="secondary" className="gap-1.5 font-normal">
                <CheckCircle2 className="h-3.5 w-3.5 text-primary" />
                <span>API Online · {health.model.split('/').pop()}</span>
              </Badge>
            ) : healthError ? (
              <Badge variant="destructive" className="gap-1.5 font-normal">
                <AlertCircle className="h-3.5 w-3.5" />
                <span>API Offline (start uvicorn on :8000)</span>
              </Badge>
            ) : (
              <Badge variant="outline">Connecting…</Badge>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto grid max-w-7xl gap-6 px-4 py-6 sm:px-6 lg:grid-cols-12">
        {/* Left Column: Intake & HITL Clarification */}
        <section className="space-y-6 lg:col-span-4">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-base">
                <Search className="h-4 w-4 text-primary" />
                Hiring Request
              </CardTitle>
              <CardDescription>
                Enter a role and location, or load a sample to test clear vs. HITL pause flows.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex flex-wrap gap-2">
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={() => applyPreset('clear')}
                  disabled={loading}
                >
                  Clear Sample (Data Analyst)
                </Button>
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={() => applyPreset('ambiguous')}
                  disabled={loading}
                >
                  Ambiguous Sample (Engineer)
                </Button>
              </div>

              <Separator />

              <form onSubmit={handleStart} className="space-y-4">
                <div className="space-y-1.5">
                  <Label htmlFor="role">Hiring Role *</Label>
                  <Input
                    id="role"
                    placeholder="e.g. Data Analyst, Senior Python Engineer"
                    value={role}
                    onChange={(e) => setRole(e.target.value)}
                    disabled={loading}
                    required
                  />
                </div>

                <div className="space-y-1.5">
                  <Label htmlFor="location">Location *</Label>
                  <Input
                    id="location"
                    placeholder="e.g. Bangalore, Austin, TX"
                    value={location}
                    onChange={(e) => setLocation(e.target.value)}
                    disabled={loading}
                    required
                  />
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="space-y-1.5">
                    <Label htmlFor="country">Country</Label>
                    <Select value={country} onValueChange={setCountry} disabled={loading}>
                      <SelectTrigger id="country">
                        <SelectValue placeholder="Auto-detect" />
                      </SelectTrigger>
                      <SelectContent>
                        {COUNTRIES.map((c) => (
                          <SelectItem key={c.code} value={c.code}>
                            {c.label}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  </div>

                  <div className="space-y-1.5">
                    <Label htmlFor="currency">Currency</Label>
                    <Input
                      id="currency"
                      placeholder="INR, USD"
                      value={currency}
                      onChange={(e) => setCurrency(e.target.value)}
                      disabled={loading}
                    />
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="space-y-1.5">
                    <Label htmlFor="seniority">Seniority</Label>
                    <Input
                      id="seniority"
                      placeholder="Mid, Senior"
                      value={seniority}
                      onChange={(e) => setSeniority(e.target.value)}
                      disabled={loading}
                    />
                  </div>

                  <div className="space-y-1.5">
                    <Label htmlFor="workMode">Work Mode</Label>
                    <Select value={workMode} onValueChange={setWorkMode} disabled={loading}>
                      <SelectTrigger id="workMode">
                        <SelectValue placeholder="Any" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="any">Any</SelectItem>
                        <SelectItem value="Remote">Remote</SelectItem>
                        <SelectItem value="Hybrid">Hybrid</SelectItem>
                        <SelectItem value="On-site">On-site</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                </div>

                <Button type="submit" className="w-full" disabled={loading}>
                  {loading ? (
                    <>
                      <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                      Scouting Market…
                    </>
                  ) : (
                    <>
                      <Sparkles className="mr-2 h-4 w-4" />
                      Run Market Scout
                    </>
                  )}
                </Button>
              </form>
            </CardContent>
          </Card>

          {/* Human-in-the-Loop Interrupt Card */}
          {runResult?.status === 'interrupted' && runResult.interrupt_payload && (
            <Card className="border-primary/60 shadow-sm">
              <CardHeader>
                <CardTitle className="flex items-center gap-2 text-base text-primary">
                  <MessageSquareWarning className="h-4 w-4" />
                  Clarification Required (Graph Paused)
                </CardTitle>
                <CardDescription>
                  Thread <code className="text-xs">{runResult.run_id}</code> is checkpointed and
                  awaiting your answers.
                </CardDescription>
              </CardHeader>
              <CardContent>
                <form onSubmit={handleResume} className="space-y-4">
                  {(runResult.interrupt_payload.questions ?? []).map((q, idx) => (
                    <div key={idx} className="space-y-1.5">
                      <Label htmlFor={`clarify-${idx}`}>
                        {idx + 1}. {q}
                      </Label>
                      <Input
                        id={`clarify-${idx}`}
                        placeholder="Enter your answer…"
                        value={clarifyInputs[idx] ?? ''}
                        onChange={(e) =>
                          setClarifyInputs((prev) => ({ ...prev, [idx]: e.target.value }))
                        }
                        disabled={loading}
                      />
                    </div>
                  ))}
                  <Button type="submit" className="w-full" disabled={loading}>
                    {loading ? (
                      <>
                        <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                        Resuming Thread…
                      </>
                    ) : (
                      'Resume Analysis'
                    )}
                  </Button>
                </form>
              </CardContent>
            </Card>
          )}
        </section>

        {/* Right Column: Results & Intelligence Dashboard */}
        <section className="space-y-6 lg:col-span-8">
          {errorMsg && (
            <Alert variant="destructive">
              <AlertCircle className="h-4 w-4" />
              <AlertTitle>Attention</AlertTitle>
              <AlertDescription>{errorMsg}</AlertDescription>
            </Alert>
          )}

          {loading && (
            <Card>
              <CardHeader>
                <CardTitle className="text-base">Running LangGraph Pipeline…</CardTitle>
                <CardDescription>
                  Evaluating clarity, calling Adzuna via tool-calling, normalizing postings, and
                  extracting skills with NVIDIA NIM.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="grid gap-3 sm:grid-cols-4">
                  <Skeleton className="h-20 w-full" />
                  <Skeleton className="h-20 w-full" />
                  <Skeleton className="h-20 w-full" />
                  <Skeleton className="h-20 w-full" />
                </div>
                <Skeleton className="h-48 w-full" />
              </CardContent>
            </Card>
          )}

          {!loading && !brief && runResult?.status !== 'interrupted' && (
            <Card className="border-dashed">
              <CardContent className="flex flex-col items-center justify-center py-16 text-center">
                <Briefcase className="mb-3 h-10 w-10 text-muted-foreground/60" />
                <h2 className="text-base font-medium">No Market Brief Yet</h2>
                <p className="mt-1 max-w-md text-sm text-muted-foreground">
                  Submit a hiring request or click a sample preset on the left to retrieve live
                  Adzuna postings and generate an evidence-backed talent market brief.
                </p>
              </CardContent>
            </Card>
          )}

          {!loading && brief && (
            <div className="space-y-6">
              {/* Executive Summary Card */}
              <Card>
                <CardHeader className="flex flex-row flex-wrap items-start justify-between gap-4">
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <CardTitle className="text-xl">
                        {brief.role} — {brief.location}
                      </CardTitle>
                      <Badge variant={outlookVariant(brief.hiring_outlook.classification)}>
                        {brief.hiring_outlook.classification}
                      </Badge>
                    </div>
                    <CardDescription>
                      Run ID: <code>{brief.run_notes.run_id}</code> · {brief.hiring_outlook.reason}
                    </CardDescription>
                  </div>
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={() => downloadBriefJson(brief)}
                  >
                    <Download className="mr-1.5 h-4 w-4" />
                    Export JSON
                  </Button>
                </CardHeader>
                <CardContent>
                  <p className="text-sm leading-relaxed text-foreground/90">{brief.summary}</p>
                </CardContent>
              </Card>

              {/* KPI Strip */}
              <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription className="flex items-center gap-1.5">
                      <Briefcase className="h-3.5 w-3.5" />
                      Unique Postings
                    </CardDescription>
                    <CardTitle className="text-2xl">
                      {brief.demand_and_volume.total_postings}
                    </CardTitle>
                  </CardHeader>
                  <CardContent className="text-xs text-muted-foreground">
                    {brief.demand_and_volume.postings_last_7_days} in 7d ·{' '}
                    {brief.demand_and_volume.postings_last_30_days} in 30d
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription className="flex items-center gap-1.5">
                      <Building2 className="h-3.5 w-3.5" />
                      Unique Employers
                    </CardDescription>
                    <CardTitle className="text-2xl">
                      {brief.demand_and_volume.unique_employers}
                    </CardTitle>
                  </CardHeader>
                  <CardContent className="text-xs text-muted-foreground">
                    Top: {brief.demand_and_volume.top_employers[0]?.name ?? 'N/A'}
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription className="flex items-center gap-1.5">
                      <IndianRupee className="h-3.5 w-3.5" />
                      Median Compensation
                    </CardDescription>
                    <CardTitle className="text-2xl">
                      {brief.compensation.salary_available
                        ? formatMoney(brief.compensation.median, brief.compensation.currency)
                        : 'Undisclosed'}
                    </CardTitle>
                  </CardHeader>
                  <CardContent className="text-xs text-muted-foreground">
                    {brief.compensation.salary_available
                      ? `Disclosed in ${Math.round(brief.compensation.disclosure_rate * 100)}% of postings`
                      : 'No salary ranges reported'}
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader className="pb-2">
                    <CardDescription className="flex items-center gap-1.5">
                      <TrendingUp className="h-3.5 w-3.5" />
                      Top Requested Skill
                    </CardDescription>
                    <CardTitle className="text-2xl">
                      {brief.skills[0]?.skill ?? 'N/A'}
                    </CardTitle>
                  </CardHeader>
                  <CardContent className="text-xs text-muted-foreground">
                    {brief.skills[0]
                      ? `${brief.skills[0].count} postings (${brief.skills[0].percentage}%)`
                      : 'No skills matched'}
                  </CardContent>
                </Card>
              </div>

              {/* Detailed Analysis Tabs */}
              <Tabs defaultValue="skills" className="w-full">
                <TabsList className="grid w-full grid-cols-2 sm:grid-cols-4">
                  <TabsTrigger value="skills">Skills & Employers</TabsTrigger>
                  <TabsTrigger value="comp">Compensation & Recs</TabsTrigger>
                  <TabsTrigger value="insights">Insights ({brief.insights.length})</TabsTrigger>
                  <TabsTrigger value="notes">Run Notes</TabsTrigger>
                </TabsList>

                <TabsContent value="skills" className="mt-4 grid gap-4 md:grid-cols-2">
                  <Card>
                    <CardHeader>
                      <CardTitle className="text-base">Most Requested Skills</CardTitle>
                      <CardDescription>Counted once per unique posting</CardDescription>
                    </CardHeader>
                    <CardContent className="space-y-3">
                      {brief.skills.length === 0 ? (
                        <p className="text-sm text-muted-foreground">No skills extracted.</p>
                      ) : (
                        brief.skills.slice(0, 10).map((sk) => (
                          <div key={sk.skill} className="space-y-1">
                            <div className="flex items-center justify-between text-sm">
                              <span className="font-medium">{sk.skill}</span>
                              <span className="text-xs text-muted-foreground">
                                {sk.count} ({sk.percentage}%) · {sk.category}
                              </span>
                            </div>
                            <Progress value={Math.min(100, sk.percentage)} className="h-2" />
                          </div>
                        ))
                      )}
                    </CardContent>
                  </Card>

                  <Card>
                    <CardHeader>
                      <CardTitle className="text-base">Top Hiring Employers</CardTitle>
                      <CardDescription>Active companies in retrieved postings</CardDescription>
                    </CardHeader>
                    <CardContent>
                      {brief.demand_and_volume.top_employers.length === 0 ? (
                        <p className="text-sm text-muted-foreground">No employers disclosed.</p>
                      ) : (
                        <Table>
                          <TableHeader>
                            <TableRow>
                              <TableHead>Employer</TableHead>
                              <TableHead className="text-right">Postings</TableHead>
                            </TableRow>
                          </TableHeader>
                          <TableBody>
                            {brief.demand_and_volume.top_employers.map((emp) => (
                              <TableRow key={emp.name}>
                                <TableCell className="font-medium">{emp.name}</TableCell>
                                <TableCell className="text-right">{emp.posting_count}</TableCell>
                              </TableRow>
                            ))}
                          </TableBody>
                        </Table>
                      )}
                    </CardContent>
                  </Card>
                </TabsContent>

                <TabsContent value="comp" className="mt-4 grid gap-4 md:grid-cols-2">
                  <Card>
                    <CardHeader>
                      <CardTitle className="text-base">Compensation Percentiles</CardTitle>
                      <CardDescription>
                        {brief.compensation.salary_available
                          ? `${brief.compensation.currency} / ${brief.compensation.period} (${brief.compensation.disclosed_count} disclosed)`
                          : 'Salary data unavailable'}
                      </CardDescription>
                    </CardHeader>
                    <CardContent>
                      {brief.compensation.salary_available ? (
                        <Table>
                          <TableBody>
                            <TableRow>
                              <TableCell>Minimum</TableCell>
                              <TableCell className="text-right font-medium">
                                {formatMoney(
                                  brief.compensation.minimum,
                                  brief.compensation.currency,
                                )}
                              </TableCell>
                            </TableRow>
                            <TableRow>
                              <TableCell>25th Percentile (P25)</TableCell>
                              <TableCell className="text-right font-medium">
                                {formatMoney(brief.compensation.p25, brief.compensation.currency)}
                              </TableCell>
                            </TableRow>
                            <TableRow>
                              <TableCell>Median (P50)</TableCell>
                              <TableCell className="text-right font-semibold text-primary">
                                {formatMoney(
                                  brief.compensation.median,
                                  brief.compensation.currency,
                                )}
                              </TableCell>
                            </TableRow>
                            <TableRow>
                              <TableCell>75th Percentile (P75)</TableCell>
                              <TableCell className="text-right font-medium">
                                {formatMoney(brief.compensation.p75, brief.compensation.currency)}
                              </TableCell>
                            </TableRow>
                            <TableRow>
                              <TableCell>Maximum</TableCell>
                              <TableCell className="text-right font-medium">
                                {formatMoney(
                                  brief.compensation.maximum,
                                  brief.compensation.currency,
                                )}
                              </TableCell>
                            </TableRow>
                          </TableBody>
                        </Table>
                      ) : (
                        <p className="text-sm text-muted-foreground">
                          Employers did not disclose salary figures in these postings.
                        </p>
                      )}
                    </CardContent>
                  </Card>

                  <Card>
                    <CardHeader>
                      <CardTitle className="text-base">Hiring Recommendations</CardTitle>
                      <CardDescription>Client-ready job ad guidance</CardDescription>
                    </CardHeader>
                    <CardContent className="space-y-4">
                      <div>
                        <p className="text-xs text-muted-foreground">Suggested Job Title</p>
                        <p className="text-base font-semibold">
                          {brief.recommendations.suggested_job_title}
                        </p>
                      </div>
                      <div>
                        <p className="text-xs text-muted-foreground">
                          Recommended Band ({brief.recommendations.salary_band.currency}/
                          {brief.recommendations.salary_band.period})
                        </p>
                        <p className="text-sm font-medium">
                          {formatMoney(
                            brief.recommendations.salary_band.minimum,
                            brief.recommendations.salary_band.currency,
                          )}{' '}
                          –{' '}
                          {formatMoney(
                            brief.recommendations.salary_band.maximum,
                            brief.recommendations.salary_band.currency,
                          )}
                        </p>
                      </div>
                      <div>
                        <p className="mb-2 text-xs text-muted-foreground">
                          Priority Skills to Lead With
                        </p>
                        <div className="flex flex-wrap gap-1.5">
                          {brief.recommendations.priority_skills.map((skill) => (
                            <Badge key={skill} variant="secondary">
                              {skill}
                            </Badge>
                          ))}
                        </div>
                      </div>
                    </CardContent>
                  </Card>
                </TabsContent>

                <TabsContent value="insights" className="mt-4 space-y-3">
                  {brief.insights.map((ins, i) => (
                    <Card key={i}>
                      <CardHeader className="pb-2">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <CardTitle className="text-sm font-semibold">{ins.finding}</CardTitle>
                          <div className="flex items-center gap-2">
                            <Badge variant={confidenceVariant(ins.confidence)}>
                              {ins.confidence} Confidence
                            </Badge>
                            <Badge variant="outline">
                              {ins.supporting_postings} postings
                            </Badge>
                          </div>
                        </div>
                      </CardHeader>
                      <CardContent>
                        <p className="text-sm text-muted-foreground">{ins.explanation}</p>
                      </CardContent>
                    </Card>
                  ))}
                </TabsContent>

                <TabsContent value="notes" className="mt-4">
                  <Card>
                    <CardHeader>
                      <CardTitle className="flex items-center gap-2 text-base">
                        <MapPin className="h-4 w-4 text-primary" />
                        Audit Trail & Data Limitations
                      </CardTitle>
                    </CardHeader>
                    <CardContent className="space-y-4 text-sm">
                      <div>
                        <p className="font-medium">Clarification Questions Asked</p>
                        {brief.run_notes.questions_asked.length === 0 ? (
                          <p className="text-muted-foreground">None (clear request)</p>
                        ) : (
                          <ul className="mt-1 list-disc pl-5 text-muted-foreground">
                            {brief.run_notes.questions_asked.map((q, i) => (
                              <li key={i}>{q}</li>
                            ))}
                          </ul>
                        )}
                      </div>

                      {Object.keys(brief.run_notes.answers_received).length > 0 && (
                        <div>
                          <p className="font-medium">Answers Received</p>
                          <pre className="mt-1 rounded-md bg-muted p-2 text-xs">
                            {JSON.stringify(brief.run_notes.answers_received, null, 2)}
                          </pre>
                        </div>
                      )}

                      {brief.run_notes.assumptions.length > 0 && (
                        <div>
                          <p className="font-medium">Assumptions</p>
                          <ul className="mt-1 list-disc pl-5 text-muted-foreground">
                            {brief.run_notes.assumptions.map((a, i) => (
                              <li key={i}>{a}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      {brief.run_notes.limitations.length > 0 && (
                        <div>
                          <p className="font-medium">Limitations</p>
                          <ul className="mt-1 list-disc pl-5 text-muted-foreground">
                            {brief.run_notes.limitations.map((l, i) => (
                              <li key={i}>{l}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </CardContent>
                  </Card>
                </TabsContent>
              </Tabs>
            </div>
          )}
        </section>
      </main>
    </div>
  )
}

export default App
