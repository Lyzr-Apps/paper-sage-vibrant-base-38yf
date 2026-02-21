'use client'

import React, { useState, useEffect, useRef, useCallback } from 'react'
import { callAIAgent, uploadFiles } from '@/lib/aiAgent'
import { uploadAndTrainDocument, getDocuments, deleteDocuments } from '@/lib/ragKnowledgeBase'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Badge } from '@/components/ui/badge'
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from '@/components/ui/card'
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Skeleton } from '@/components/ui/skeleton'
import { Separator } from '@/components/ui/separator'
import { Switch } from '@/components/ui/switch'
import { Label } from '@/components/ui/label'
import { Progress } from '@/components/ui/progress'
import { Accordion, AccordionItem, AccordionTrigger, AccordionContent } from '@/components/ui/accordion'
import { Checkbox } from '@/components/ui/checkbox'
import { FiBookOpen, FiFileText, FiMessageSquare, FiGitMerge, FiUpload, FiSearch, FiSend, FiTrash2, FiCopy, FiChevronRight, FiLoader, FiCheck, FiAlertCircle, FiX, FiArrowRight, FiCheckCircle } from 'react-icons/fi'

// --- Agent IDs ---
const PAPER_ANALYSIS_AGENT_ID = '699959b4a4f57aa46126cb12'
const RESEARCH_QA_AGENT_ID = '699959b433bee1a8dbeac26d'
const COMPARATIVE_ANALYSIS_AGENT_ID = '699959b4a4f57aa46126cb14'
const RAG_ID = '699959893dc9e9e52826bfd4'

// --- Interfaces ---
interface Paper {
  id: string
  fileName: string
  title: string
  uploadDate: string
  status: 'pending' | 'analyzed'
  assetIds: string[]
  analysis?: PaperAnalysis
}

interface PaperAnalysis {
  paper_title: string
  sections: Array<{ title: string; summary: string }>
  key_points: Array<{ point: string; category: string; importance: string }>
  citations: Array<{ authors: string; title: string; year: string; source: string }>
}

interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
  sources?: Array<{ paper_title: string; page_reference: string; relevant_quote: string }>
  follow_up_questions?: string[]
  timestamp: string
}

interface ComparisonResult {
  themes: Array<{ theme_name: string; description: string; papers_addressing: string[] }>
  consensus_points: Array<{ point: string; supporting_papers: string[]; evidence: string }>
  contradictions: Array<{ topic: string; positions: Array<{ paper: string; position: string }> }>
  research_gaps: Array<{ gap: string; significance: string; potential_research_direction: string }>
}

// --- Helpers ---
function parseAgentResponse(result: any): any {
  try {
    const rawResult = result?.response?.result
    if (!rawResult) return null
    if (typeof rawResult === 'string') {
      try {
        return JSON.parse(rawResult)
      } catch {
        return { text: rawResult }
      }
    }
    return rawResult
  } catch {
    return null
  }
}

function generateId(): string {
  return Math.random().toString(36).substring(2, 15) + Math.random().toString(36).substring(2, 15)
}

function formatInline(text: string) {
  const parts = text.split(/\*\*(.*?)\*\*/g)
  if (parts.length === 1) return text
  return parts.map((part, i) =>
    i % 2 === 1 ? (
      <strong key={i} className="font-semibold">
        {part}
      </strong>
    ) : (
      part
    )
  )
}

function renderMarkdown(text: string) {
  if (!text) return null
  return (
    <div className="space-y-2">
      {text.split('\n').map((line, i) => {
        if (line.startsWith('### '))
          return (
            <h4 key={i} className="font-semibold text-sm mt-3 mb-1 font-serif">
              {line.slice(4)}
            </h4>
          )
        if (line.startsWith('## '))
          return (
            <h3 key={i} className="font-semibold text-base mt-3 mb-1 font-serif">
              {line.slice(3)}
            </h3>
          )
        if (line.startsWith('# '))
          return (
            <h2 key={i} className="font-bold text-lg mt-4 mb-2 font-serif">
              {line.slice(2)}
            </h2>
          )
        if (line.startsWith('- ') || line.startsWith('* '))
          return (
            <li key={i} className="ml-4 list-disc text-sm leading-relaxed">
              {formatInline(line.slice(2))}
            </li>
          )
        if (/^\d+\.\s/.test(line))
          return (
            <li key={i} className="ml-4 list-decimal text-sm leading-relaxed">
              {formatInline(line.replace(/^\d+\.\s/, ''))}
            </li>
          )
        if (!line.trim()) return <div key={i} className="h-1" />
        return (
          <p key={i} className="text-sm leading-relaxed">
            {formatInline(line)}
          </p>
        )
      })}
    </div>
  )
}

// --- Sample Data ---
const SAMPLE_PAPERS: Paper[] = [
  {
    id: 'sample-1',
    fileName: 'attention_is_all_you_need.pdf',
    title: 'Attention Is All You Need',
    uploadDate: '2026-02-18',
    status: 'analyzed',
    assetIds: ['sample-asset-1'],
    analysis: {
      paper_title: 'Attention Is All You Need',
      sections: [
        { title: 'Abstract', summary: 'The paper proposes the Transformer, a novel architecture based entirely on attention mechanisms, dispensing with recurrence and convolutions. Experiments on machine translation tasks demonstrate superior quality while being more parallelizable and faster to train.' },
        { title: 'Introduction', summary: 'Recurrent neural networks, particularly LSTM and GRU, have been the dominant approach for sequence modeling. The Transformer model avoids recurrence entirely, relying on attention mechanisms to draw global dependencies between input and output.' },
        { title: 'Model Architecture', summary: 'The Transformer follows an encoder-decoder structure using stacked self-attention and point-wise, fully connected layers for both the encoder and decoder. Multi-head attention allows the model to jointly attend to information from different representation subspaces.' },
        { title: 'Results', summary: 'The Transformer achieves 28.4 BLEU on the WMT 2014 English-to-German translation task, improving over the existing best results by over 2 BLEU. Training costs are significantly reduced compared to recurrent architectures.' },
      ],
      key_points: [
        { point: 'Self-attention mechanism replaces recurrence entirely for sequence modeling', category: 'contribution', importance: 'high' },
        { point: 'Multi-head attention enables attending to multiple representation subspaces simultaneously', category: 'contribution', importance: 'high' },
        { point: 'Positional encoding is required since the model lacks inherent sequence order', category: 'finding', importance: 'medium' },
        { point: 'Model achieves state-of-the-art BLEU scores on English-to-German and English-to-French translation', category: 'finding', importance: 'high' },
        { point: 'Computational complexity per layer is lower than recurrent layers for typical sequence lengths', category: 'finding', importance: 'medium' },
        { point: 'The model has not been tested extensively on tasks beyond machine translation', category: 'limitation', importance: 'low' },
      ],
      citations: [
        { authors: 'Bahdanau, D., Cho, K., Bengio, Y.', title: 'Neural Machine Translation by Jointly Learning to Align and Translate', year: '2015', source: 'ICLR' },
        { authors: 'Hochreiter, S., Schmidhuber, J.', title: 'Long Short-Term Memory', year: '1997', source: 'Neural Computation' },
        { authors: 'He, K., Zhang, X., Ren, S., Sun, J.', title: 'Deep Residual Learning for Image Recognition', year: '2016', source: 'CVPR' },
      ],
    },
  },
  {
    id: 'sample-2',
    fileName: 'bert_pretraining.pdf',
    title: 'BERT: Pre-training of Deep Bidirectional Transformers',
    uploadDate: '2026-02-19',
    status: 'analyzed',
    assetIds: ['sample-asset-2'],
    analysis: {
      paper_title: 'BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding',
      sections: [
        { title: 'Abstract', summary: 'BERT introduces a new language representation model designed to pre-train deep bidirectional representations by conditioning on both left and right context in all layers.' },
        { title: 'Method', summary: 'BERT uses masked language modeling (MLM) and next sentence prediction (NSP) for pre-training. The model architecture is a multi-layer bidirectional Transformer encoder.' },
      ],
      key_points: [
        { point: 'Bidirectional pre-training enables richer language understanding', category: 'contribution', importance: 'high' },
        { point: 'Fine-tuning approach achieves state-of-the-art on 11 NLP tasks', category: 'finding', importance: 'high' },
        { point: 'Large model size requires significant computational resources', category: 'limitation', importance: 'medium' },
      ],
      citations: [
        { authors: 'Vaswani, A. et al.', title: 'Attention Is All You Need', year: '2017', source: 'NeurIPS' },
        { authors: 'Peters, M. et al.', title: 'Deep contextualized word representations', year: '2018', source: 'NAACL' },
      ],
    },
  },
  {
    id: 'sample-3',
    fileName: 'gpt3_language_models.pdf',
    title: 'Language Models are Few-Shot Learners',
    uploadDate: '2026-02-20',
    status: 'pending',
    assetIds: ['sample-asset-3'],
  },
]

const SAMPLE_CHAT_MESSAGES: ChatMessage[] = [
  {
    role: 'user',
    content: 'What is the key innovation of the Transformer architecture?',
    timestamp: '2026-02-20T10:00:00Z',
  },
  {
    role: 'assistant',
    content: 'The key innovation of the Transformer architecture is the **self-attention mechanism**, which replaces the traditional recurrence and convolution operations used in sequence-to-sequence models. This mechanism allows the model to directly compute relationships between all positions in a sequence simultaneously, enabling:\n\n- **Parallelization**: Unlike RNNs which process tokens sequentially, self-attention computes all positions in parallel\n- **Long-range dependencies**: Direct connections between any two positions regardless of distance\n- **Multi-head attention**: Multiple attention heads capture different types of relationships\n\nThe positional encoding scheme compensates for the lack of inherent sequential processing.',
    sources: [
      { paper_title: 'Attention Is All You Need', page_reference: 'Section 3.2', relevant_quote: 'Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions.' },
    ],
    follow_up_questions: [
      'How does multi-head attention differ from single-head attention?',
      'What are the computational advantages of self-attention over recurrence?',
      'How do positional encodings work in the Transformer?',
    ],
    timestamp: '2026-02-20T10:00:05Z',
  },
]

const SAMPLE_COMPARISON: ComparisonResult = {
  themes: [
    { theme_name: 'Attention Mechanisms', description: 'Both papers build upon the attention mechanism as a core component, with Transformer introducing it as the sole mechanism and BERT leveraging it for bidirectional pre-training.', papers_addressing: ['Attention Is All You Need', 'BERT'] },
    { theme_name: 'Transfer Learning', description: 'BERT demonstrates the power of pre-training on large corpora and fine-tuning on downstream tasks, extending the Transformer architecture for transfer learning.', papers_addressing: ['BERT'] },
  ],
  consensus_points: [
    { point: 'Self-attention is effective for capturing long-range dependencies in language', supporting_papers: ['Attention Is All You Need', 'BERT'], evidence: 'Both papers achieve state-of-the-art results on language tasks using attention-based architectures.' },
  ],
  contradictions: [
    { topic: 'Training objective', positions: [{ paper: 'Attention Is All You Need', position: 'Uses standard sequence-to-sequence training with teacher forcing' }, { paper: 'BERT', position: 'Uses masked language modeling and next sentence prediction for unsupervised pre-training' }] },
  ],
  research_gaps: [
    { gap: 'Efficient attention for very long sequences', significance: 'Both architectures have quadratic complexity in sequence length, limiting scalability', potential_research_direction: 'Sparse attention patterns, linear attention approximations, or hierarchical attention mechanisms' },
  ],
}

// --- Agent Info Data ---
const AGENTS = [
  { id: PAPER_ANALYSIS_AGENT_ID, name: 'Paper Analysis Agent', purpose: 'Analyzes research papers for sections, key points, and citations' },
  { id: RESEARCH_QA_AGENT_ID, name: 'Research Q&A Agent', purpose: 'Answers questions using the uploaded knowledge base' },
  { id: COMPARATIVE_ANALYSIS_AGENT_ID, name: 'Comparative Analysis Agent', purpose: 'Compares multiple papers for themes, consensus, and gaps' },
]

// --- ErrorBoundary ---
class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { hasError: boolean; error: string }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props)
    this.state = { hasError: false, error: '' }
  }
  static getDerivedStateFromError(error: Error) {
    return { hasError: true, error: error.message }
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen flex items-center justify-center bg-background text-foreground">
          <div className="text-center p-8 max-w-md">
            <h2 className="text-xl font-semibold mb-2 font-serif">Something went wrong</h2>
            <p className="text-muted-foreground mb-4 text-sm">{this.state.error}</p>
            <button onClick={() => this.setState({ hasError: false, error: '' })} className="px-4 py-2 bg-primary text-primary-foreground text-sm">
              Try again
            </button>
          </div>
        </div>
      )
    }
    return this.props.children
  }
}

// --- Inline Components ---

function SkeletonAnalysis() {
  return (
    <div className="space-y-4">
      <Skeleton className="h-6 w-3/4" />
      <Skeleton className="h-4 w-full" />
      <Skeleton className="h-4 w-5/6" />
      <Skeleton className="h-20 w-full" />
      <Skeleton className="h-4 w-2/3" />
      <Skeleton className="h-20 w-full" />
      <Skeleton className="h-4 w-1/2" />
    </div>
  )
}

function ImportanceBadge({ importance }: { importance: string }) {
  const lower = (importance ?? '').toLowerCase()
  if (lower === 'high') return <Badge className="bg-[hsl(0,80%,45%)] text-white border-0 rounded-none text-[10px] uppercase tracking-wider">High</Badge>
  if (lower === 'medium') return <Badge className="bg-amber-600 text-white border-0 rounded-none text-[10px] uppercase tracking-wider">Medium</Badge>
  return <Badge variant="secondary" className="rounded-none text-[10px] uppercase tracking-wider">Low</Badge>
}

function CategoryBadge({ category }: { category: string }) {
  const lower = (category ?? '').toLowerCase()
  if (lower === 'finding') return <Badge variant="outline" className="rounded-none text-[10px] uppercase tracking-wider border-foreground/30">Finding</Badge>
  if (lower === 'contribution') return <Badge variant="outline" className="rounded-none text-[10px] uppercase tracking-wider border-[hsl(0,80%,45%)] text-[hsl(0,80%,45%)]">Contribution</Badge>
  return <Badge variant="outline" className="rounded-none text-[10px] uppercase tracking-wider border-amber-600 text-amber-600">Limitation</Badge>
}

function StatusBadge({ status }: { status: string }) {
  if (status === 'analyzed') return <Badge className="bg-emerald-700 text-white border-0 rounded-none text-[10px] uppercase tracking-wider">Analyzed</Badge>
  return <Badge variant="secondary" className="rounded-none text-[10px] uppercase tracking-wider">Pending</Badge>
}

function AgentStatusPanel({ activeAgentId }: { activeAgentId: string | null }) {
  return (
    <div className="border-t border-border p-4">
      <p className="text-[10px] uppercase tracking-wider text-muted-foreground mb-3 font-sans">Agents</p>
      <div className="space-y-2">
        {AGENTS.map((agent) => (
          <div key={agent.id} className="flex items-start gap-2">
            <div className={`mt-1.5 w-1.5 h-1.5 rounded-full flex-shrink-0 ${activeAgentId === agent.id ? 'bg-[hsl(0,80%,45%)] animate-pulse' : 'bg-muted-foreground/40'}`} />
            <div className="min-w-0">
              <p className="text-xs font-medium truncate">{agent.name}</p>
              <p className="text-[10px] text-muted-foreground leading-tight">{agent.purpose}</p>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

// --- Main Page ---
export default function Page() {
  // Navigation
  const [activeScreen, setActiveScreen] = useState<'library' | 'analysis' | 'chat' | 'compare'>('library')

  // Papers
  const [papers, setPapers] = useState<Paper[]>([])
  const [selectedPaperId, setSelectedPaperId] = useState<string | null>(null)
  const [searchQuery, setSearchQuery] = useState('')

  // Upload
  const [uploading, setUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [uploadError, setUploadError] = useState<string | null>(null)
  const [uploadSuccess, setUploadSuccess] = useState<string | null>(null)
  const [dragOver, setDragOver] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)

  // Analysis
  const [analyzing, setAnalyzing] = useState(false)
  const [analysisError, setAnalysisError] = useState<string | null>(null)
  const [analysisTab, setAnalysisTab] = useState('summary')

  // Chat
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([])
  const [chatInput, setChatInput] = useState('')
  const [chatLoading, setChatLoading] = useState(false)
  const [chatError, setChatError] = useState<string | null>(null)
  const chatEndRef = useRef<HTMLDivElement>(null)

  // Compare
  const [selectedPaperIds, setSelectedPaperIds] = useState<string[]>([])
  const [comparisonResult, setComparisonResult] = useState<ComparisonResult | null>(null)
  const [comparing, setComparing] = useState(false)
  const [compareError, setCompareError] = useState<string | null>(null)

  // Active agent
  const [activeAgentId, setActiveAgentId] = useState<string | null>(null)

  // Sample data toggle
  const [showSampleData, setShowSampleData] = useState(false)

  // Clipboard copy feedback
  const [copiedIndex, setCopiedIndex] = useState<number | null>(null)

  // Effective data
  const effectivePapers = showSampleData && papers.length === 0 ? SAMPLE_PAPERS : papers
  const effectiveChatMessages = showSampleData && chatMessages.length === 0 ? SAMPLE_CHAT_MESSAGES : chatMessages
  const effectiveComparison = showSampleData && !comparisonResult ? SAMPLE_COMPARISON : comparisonResult

  const selectedPaper = effectivePapers.find((p) => p.id === selectedPaperId) ?? null

  const filteredPapers = effectivePapers.filter((p) =>
    p.title.toLowerCase().includes(searchQuery.toLowerCase()) || p.fileName.toLowerCase().includes(searchQuery.toLowerCase())
  )

  // Scroll chat to bottom
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [chatMessages, effectiveChatMessages])

  // Clear status messages after delay
  useEffect(() => {
    if (uploadSuccess) {
      const t = setTimeout(() => setUploadSuccess(null), 4000)
      return () => clearTimeout(t)
    }
  }, [uploadSuccess])

  // --- Upload Handler ---
  const handleFileUpload = useCallback(async (files: FileList | null) => {
    if (!files || files.length === 0) return
    const file = files[0]
    if (file.type !== 'application/pdf') {
      setUploadError('Only PDF files are supported.')
      return
    }
    setUploading(true)
    setUploadError(null)
    setUploadSuccess(null)
    setUploadProgress(10)

    try {
      setUploadProgress(30)
      const [uploadResult, ragResult] = await Promise.all([
        uploadFiles(file),
        uploadAndTrainDocument(RAG_ID, file),
      ])
      setUploadProgress(80)

      if (!uploadResult.success) {
        setUploadError(uploadResult.error ?? 'Failed to upload file.')
        setUploading(false)
        setUploadProgress(0)
        return
      }

      const newPaper: Paper = {
        id: generateId(),
        fileName: file.name,
        title: file.name.replace(/\.pdf$/i, '').replace(/[_-]/g, ' '),
        uploadDate: new Date().toISOString().split('T')[0],
        status: 'pending',
        assetIds: Array.isArray(uploadResult.asset_ids) ? uploadResult.asset_ids : [],
      }

      setPapers((prev) => [...prev, newPaper])
      setUploadProgress(100)
      setUploadSuccess(`"${newPaper.title}" uploaded successfully.`)
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Upload failed.')
    } finally {
      setUploading(false)
      setTimeout(() => setUploadProgress(0), 1000)
    }
  }, [])

  // --- Analysis Handler ---
  const handleAnalyzePaper = useCallback(async (paper: Paper) => {
    setAnalyzing(true)
    setAnalysisError(null)
    setActiveAgentId(PAPER_ANALYSIS_AGENT_ID)

    try {
      const message = `Analyze this research paper thoroughly. The paper is titled "${paper.title}" (filename: ${paper.fileName}). Provide section-by-section summaries, extract key findings, contributions, limitations, and list all citations.`
      const result = await callAIAgent(message, PAPER_ANALYSIS_AGENT_ID, {
        assets: paper.assetIds,
      })

      if (result.success) {
        const parsed = parseAgentResponse(result)
        if (parsed) {
          const analysis: PaperAnalysis = {
            paper_title: parsed.paper_title ?? paper.title,
            sections: Array.isArray(parsed.sections) ? parsed.sections : [],
            key_points: Array.isArray(parsed.key_points) ? parsed.key_points : [],
            citations: Array.isArray(parsed.citations) ? parsed.citations : [],
          }
          setPapers((prev) =>
            prev.map((p) => (p.id === paper.id ? { ...p, status: 'analyzed' as const, analysis } : p))
          )
        } else {
          setAnalysisError('Could not parse analysis results.')
        }
      } else {
        setAnalysisError(result.error ?? 'Analysis failed.')
      }
    } catch (err) {
      setAnalysisError(err instanceof Error ? err.message : 'Analysis failed.')
    } finally {
      setAnalyzing(false)
      setActiveAgentId(null)
    }
  }, [])

  // --- Chat Handler ---
  const handleSendChat = useCallback(async (messageText?: string) => {
    const text = messageText ?? chatInput
    if (!text.trim()) return
    setChatInput('')
    setChatError(null)

    const userMessage: ChatMessage = {
      role: 'user',
      content: text.trim(),
      timestamp: new Date().toISOString(),
    }
    setChatMessages((prev) => [...prev, userMessage])
    setChatLoading(true)
    setActiveAgentId(RESEARCH_QA_AGENT_ID)

    try {
      const result = await callAIAgent(text.trim(), RESEARCH_QA_AGENT_ID)
      if (result.success) {
        const parsed = parseAgentResponse(result)
        const assistantMessage: ChatMessage = {
          role: 'assistant',
          content: parsed?.answer ?? parsed?.text ?? 'I could not generate a response.',
          sources: Array.isArray(parsed?.sources) ? parsed.sources : [],
          follow_up_questions: Array.isArray(parsed?.follow_up_questions) ? parsed.follow_up_questions : [],
          timestamp: new Date().toISOString(),
        }
        setChatMessages((prev) => [...prev, assistantMessage])
      } else {
        setChatError(result.error ?? 'Failed to get response.')
      }
    } catch (err) {
      setChatError(err instanceof Error ? err.message : 'Chat failed.')
    } finally {
      setChatLoading(false)
      setActiveAgentId(null)
    }
  }, [chatInput])

  // --- Compare Handler ---
  const handleCompare = useCallback(async () => {
    if (selectedPaperIds.length < 2) return
    setComparing(true)
    setCompareError(null)
    setActiveAgentId(COMPARATIVE_ANALYSIS_AGENT_ID)

    const selectedTitles = effectivePapers
      .filter((p) => selectedPaperIds.includes(p.id))
      .map((p) => p.title)

    try {
      const message = `Compare these papers: ${selectedTitles.join(', ')}. Identify themes, consensus points, contradictions, and research gaps across these papers.`
      const result = await callAIAgent(message, COMPARATIVE_ANALYSIS_AGENT_ID)

      if (result.success) {
        const parsed = parseAgentResponse(result)
        if (parsed) {
          setComparisonResult({
            themes: Array.isArray(parsed.themes) ? parsed.themes : [],
            consensus_points: Array.isArray(parsed.consensus_points) ? parsed.consensus_points : [],
            contradictions: Array.isArray(parsed.contradictions) ? parsed.contradictions : [],
            research_gaps: Array.isArray(parsed.research_gaps) ? parsed.research_gaps : [],
          })
        } else {
          setCompareError('Could not parse comparison results.')
        }
      } else {
        setCompareError(result.error ?? 'Comparison failed.')
      }
    } catch (err) {
      setCompareError(err instanceof Error ? err.message : 'Comparison failed.')
    } finally {
      setComparing(false)
      setActiveAgentId(null)
    }
  }, [selectedPaperIds, effectivePapers])

  // --- Copy citation ---
  const handleCopyCitation = useCallback((citation: { authors: string; title: string; year: string; source: string }, index: number) => {
    const text = `${citation.authors} (${citation.year}). ${citation.title}. ${citation.source}.`
    navigator.clipboard.writeText(text).then(() => {
      setCopiedIndex(index)
      setTimeout(() => setCopiedIndex(null), 2000)
    })
  }, [])

  // --- Delete Paper ---
  const handleDeletePaper = useCallback((paperId: string) => {
    setPapers((prev) => prev.filter((p) => p.id !== paperId))
    if (selectedPaperId === paperId) {
      setSelectedPaperId(null)
      setActiveScreen('library')
    }
  }, [selectedPaperId])

  // --- Toggle compare paper ---
  const toggleComparePaper = useCallback((paperId: string) => {
    setSelectedPaperIds((prev) => {
      if (prev.includes(paperId)) return prev.filter((id) => id !== paperId)
      if (prev.length >= 4) return prev
      return [...prev, paperId]
    })
  }, [])

  // --- Render ---
  return (
    <ErrorBoundary>
      <div className="min-h-screen bg-background text-foreground flex font-sans">
        {/* --- Sidebar --- */}
        <aside className="w-[280px] flex-shrink-0 bg-[hsl(0,0%,96%)] border-r border-border flex flex-col h-screen sticky top-0">
          {/* Logo */}
          <div className="p-6 border-b border-border">
            <h1 className="font-serif text-2xl font-bold tracking-tight" style={{ letterSpacing: '-0.02em' }}>ScholarMind</h1>
            <p className="text-[11px] text-muted-foreground mt-1 uppercase tracking-widest font-sans">AI Research Assistant</p>
          </div>

          {/* Navigation */}
          <nav className="flex-1 p-3 space-y-1">
            <button onClick={() => setActiveScreen('library')} className={`w-full flex items-center gap-3 px-3 py-2.5 text-sm font-medium transition-colors ${activeScreen === 'library' ? 'bg-primary text-primary-foreground' : 'text-foreground hover:bg-muted'}`}>
              <FiBookOpen className="w-4 h-4" />
              <span>Library</span>
              {effectivePapers.length > 0 && (
                <span className={`ml-auto text-[10px] font-mono px-1.5 py-0.5 ${activeScreen === 'library' ? 'bg-primary-foreground/20 text-primary-foreground' : 'bg-muted text-muted-foreground'}`}>
                  {effectivePapers.length}
                </span>
              )}
            </button>
            <button onClick={() => setActiveScreen('analysis')} className={`w-full flex items-center gap-3 px-3 py-2.5 text-sm font-medium transition-colors ${activeScreen === 'analysis' ? 'bg-primary text-primary-foreground' : 'text-foreground hover:bg-muted'}`}>
              <FiFileText className="w-4 h-4" />
              <span>Analysis</span>
            </button>
            <button onClick={() => setActiveScreen('chat')} className={`w-full flex items-center gap-3 px-3 py-2.5 text-sm font-medium transition-colors ${activeScreen === 'chat' ? 'bg-primary text-primary-foreground' : 'text-foreground hover:bg-muted'}`}>
              <FiMessageSquare className="w-4 h-4" />
              <span>Research Chat</span>
            </button>
            <button onClick={() => setActiveScreen('compare')} className={`w-full flex items-center gap-3 px-3 py-2.5 text-sm font-medium transition-colors ${activeScreen === 'compare' ? 'bg-primary text-primary-foreground' : 'text-foreground hover:bg-muted'}`}>
              <FiGitMerge className="w-4 h-4" />
              <span>Compare</span>
            </button>
          </nav>

          {/* Agent Status */}
          <AgentStatusPanel activeAgentId={activeAgentId} />
        </aside>

        {/* --- Main Content --- */}
        <main className="flex-1 min-h-screen overflow-y-auto">
          {/* Top bar */}
          <header className="sticky top-0 z-10 bg-background border-b border-border px-8 py-4 flex items-center justify-between">
            <div>
              <h2 className="font-serif text-lg font-semibold tracking-tight" style={{ letterSpacing: '-0.02em' }}>
                {activeScreen === 'library' && 'Paper Library'}
                {activeScreen === 'analysis' && 'Paper Analysis'}
                {activeScreen === 'chat' && 'Research Chat'}
                {activeScreen === 'compare' && 'Comparative Analysis'}
              </h2>
            </div>
            <div className="flex items-center gap-4">
              <div className="flex items-center gap-2">
                <Switch id="sample-toggle" checked={showSampleData} onCheckedChange={setShowSampleData} />
                <Label htmlFor="sample-toggle" className="text-xs text-muted-foreground cursor-pointer">Sample Data</Label>
              </div>
              <Button onClick={() => fileInputRef.current?.click()} disabled={uploading} className="rounded-none text-xs uppercase tracking-wider">
                <FiUpload className="w-3.5 h-3.5 mr-1.5" />
                Upload PDF
              </Button>
              <input ref={fileInputRef} type="file" accept=".pdf" className="hidden" onChange={(e) => handleFileUpload(e.target.files)} />
            </div>
          </header>

          <div className="p-8">
            {/* === LIBRARY SCREEN === */}
            {activeScreen === 'library' && (
              <div className="space-y-6">
                {/* Upload Dropzone */}
                <div
                  className={`border-2 border-dashed p-8 text-center transition-colors cursor-pointer ${dragOver ? 'border-[hsl(0,80%,45%)] bg-[hsl(0,80%,45%)]/5' : 'border-border hover:border-muted-foreground/50'}`}
                  onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={(e) => { e.preventDefault(); setDragOver(false); handleFileUpload(e.dataTransfer.files) }}
                  onClick={() => fileInputRef.current?.click()}
                >
                  {uploading ? (
                    <div className="space-y-3">
                      <FiLoader className="w-8 h-8 mx-auto text-muted-foreground animate-spin" />
                      <p className="text-sm text-muted-foreground">Uploading and training knowledge base...</p>
                      <Progress value={uploadProgress} className="w-64 mx-auto h-1.5 rounded-none" />
                    </div>
                  ) : (
                    <div className="space-y-2">
                      <FiUpload className="w-8 h-8 mx-auto text-muted-foreground" />
                      <p className="text-sm font-medium">Drop your research paper here, or click to browse</p>
                      <p className="text-xs text-muted-foreground">Supports PDF files. Papers are added to the knowledge base automatically.</p>
                    </div>
                  )}
                </div>

                {/* Status Messages */}
                {uploadError && (
                  <div className="flex items-center gap-2 p-3 border border-[hsl(0,80%,45%)]/30 bg-[hsl(0,80%,45%)]/5 text-sm">
                    <FiAlertCircle className="w-4 h-4 text-[hsl(0,80%,45%)] flex-shrink-0" />
                    <span>{uploadError}</span>
                    <button onClick={() => setUploadError(null)} className="ml-auto"><FiX className="w-3.5 h-3.5" /></button>
                  </div>
                )}
                {uploadSuccess && (
                  <div className="flex items-center gap-2 p-3 border border-emerald-600/30 bg-emerald-50 text-sm">
                    <FiCheckCircle className="w-4 h-4 text-emerald-600 flex-shrink-0" />
                    <span>{uploadSuccess}</span>
                  </div>
                )}

                {/* Search bar */}
                {effectivePapers.length > 0 && (
                  <div className="relative">
                    <FiSearch className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
                    <Input placeholder="Search papers by title or filename..." value={searchQuery} onChange={(e) => setSearchQuery(e.target.value)} className="pl-10 rounded-none" />
                  </div>
                )}

                {/* Paper Grid */}
                {filteredPapers.length > 0 ? (
                  <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                    {filteredPapers.map((paper) => (
                      <Card key={paper.id} className="rounded-none border-border hover:border-foreground/30 transition-colors group cursor-pointer" onClick={() => { setSelectedPaperId(paper.id); setActiveScreen('analysis') }}>
                        <CardHeader className="p-4 pb-2">
                          <div className="flex items-start justify-between gap-2">
                            <CardTitle className="text-sm font-serif font-semibold leading-snug tracking-tight line-clamp-2" style={{ letterSpacing: '-0.02em' }}>{paper.title}</CardTitle>
                            <button onClick={(e) => { e.stopPropagation(); handleDeletePaper(paper.id) }} className="opacity-0 group-hover:opacity-100 transition-opacity p-1 hover:text-[hsl(0,80%,45%)]">
                              <FiTrash2 className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        </CardHeader>
                        <CardContent className="p-4 pt-0 space-y-2">
                          <p className="text-[11px] text-muted-foreground font-mono truncate">{paper.fileName}</p>
                          <div className="flex items-center justify-between">
                            <span className="text-[11px] text-muted-foreground">{paper.uploadDate}</span>
                            <StatusBadge status={paper.status} />
                          </div>
                        </CardContent>
                      </Card>
                    ))}
                  </div>
                ) : (
                  <div className="text-center py-16 space-y-3">
                    <FiBookOpen className="w-12 h-12 mx-auto text-muted-foreground/40" />
                    <p className="text-lg font-serif font-semibold">Upload your first paper to get started</p>
                    <p className="text-sm text-muted-foreground">Drop a PDF above or click the Upload button in the top bar.</p>
                    <FiArrowRight className="w-5 h-5 mx-auto text-muted-foreground/40 -rotate-90 mt-2" />
                  </div>
                )}
              </div>
            )}

            {/* === ANALYSIS SCREEN === */}
            {activeScreen === 'analysis' && (
              <div>
                {selectedPaper ? (
                  <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                    {/* Left: Paper Info */}
                    <div className="lg:col-span-1 space-y-4">
                      <Card className="rounded-none">
                        <CardHeader className="p-5">
                          <CardTitle className="text-base font-serif tracking-tight" style={{ letterSpacing: '-0.02em' }}>{selectedPaper.title}</CardTitle>
                          <CardDescription className="font-mono text-[11px] mt-2">{selectedPaper.fileName}</CardDescription>
                        </CardHeader>
                        <CardContent className="p-5 pt-0 space-y-3">
                          <div className="flex items-center justify-between text-xs">
                            <span className="text-muted-foreground">Uploaded</span>
                            <span>{selectedPaper.uploadDate}</span>
                          </div>
                          <div className="flex items-center justify-between text-xs">
                            <span className="text-muted-foreground">Status</span>
                            <StatusBadge status={selectedPaper.status} />
                          </div>
                          <Separator className="my-2" />
                          <Button onClick={() => handleAnalyzePaper(selectedPaper)} disabled={analyzing} className="w-full rounded-none text-xs uppercase tracking-wider">
                            {analyzing ? (
                              <>
                                <FiLoader className="w-3.5 h-3.5 mr-1.5 animate-spin" />
                                Analyzing...
                              </>
                            ) : (
                              <>
                                <FiFileText className="w-3.5 h-3.5 mr-1.5" />
                                {selectedPaper.status === 'analyzed' ? 'Re-analyze' : 'Analyze Paper'}
                              </>
                            )}
                          </Button>
                          {analysisError && (
                            <div className="flex items-start gap-2 p-2 border border-[hsl(0,80%,45%)]/30 bg-[hsl(0,80%,45%)]/5 text-xs">
                              <FiAlertCircle className="w-3.5 h-3.5 text-[hsl(0,80%,45%)] flex-shrink-0 mt-0.5" />
                              <span>{analysisError}</span>
                            </div>
                          )}
                        </CardContent>
                      </Card>

                      <Button variant="outline" onClick={() => { setSelectedPaperId(null); setActiveScreen('library') }} className="rounded-none text-xs w-full">
                        <FiChevronRight className="w-3.5 h-3.5 mr-1 rotate-180" />
                        Back to Library
                      </Button>
                    </div>

                    {/* Right: Analysis Results */}
                    <div className="lg:col-span-2">
                      {analyzing ? (
                        <Card className="rounded-none">
                          <CardHeader className="p-5">
                            <CardTitle className="text-sm font-serif">Analyzing paper...</CardTitle>
                          </CardHeader>
                          <CardContent className="p-5 pt-0">
                            <SkeletonAnalysis />
                          </CardContent>
                        </Card>
                      ) : selectedPaper.analysis ? (
                        <Tabs value={analysisTab} onValueChange={setAnalysisTab}>
                          <TabsList className="rounded-none w-full justify-start bg-muted/50 p-0 h-auto border-b border-border">
                            <TabsTrigger value="summary" className="rounded-none data-[state=active]:bg-background data-[state=active]:border-b-2 data-[state=active]:border-foreground px-4 py-2.5 text-xs uppercase tracking-wider">Summary</TabsTrigger>
                            <TabsTrigger value="keypoints" className="rounded-none data-[state=active]:bg-background data-[state=active]:border-b-2 data-[state=active]:border-foreground px-4 py-2.5 text-xs uppercase tracking-wider">Key Points</TabsTrigger>
                            <TabsTrigger value="citations" className="rounded-none data-[state=active]:bg-background data-[state=active]:border-b-2 data-[state=active]:border-foreground px-4 py-2.5 text-xs uppercase tracking-wider">Citations</TabsTrigger>
                          </TabsList>

                          <TabsContent value="summary" className="mt-0">
                            <Card className="rounded-none border-t-0">
                              <CardHeader className="p-5 pb-2">
                                <CardTitle className="text-base font-serif tracking-tight" style={{ letterSpacing: '-0.02em' }}>
                                  {selectedPaper.analysis?.paper_title ?? selectedPaper.title}
                                </CardTitle>
                              </CardHeader>
                              <CardContent className="p-5 pt-2">
                                {Array.isArray(selectedPaper.analysis?.sections) && selectedPaper.analysis.sections.length > 0 ? (
                                  <Accordion type="multiple" className="w-full">
                                    {selectedPaper.analysis.sections.map((section, idx) => (
                                      <AccordionItem key={idx} value={`section-${idx}`} className="border-border">
                                        <AccordionTrigger className="text-sm font-serif font-medium py-3 hover:no-underline">
                                          {section?.title ?? `Section ${idx + 1}`}
                                        </AccordionTrigger>
                                        <AccordionContent>
                                          <div className="text-sm leading-relaxed text-muted-foreground">
                                            {renderMarkdown(section?.summary ?? '')}
                                          </div>
                                        </AccordionContent>
                                      </AccordionItem>
                                    ))}
                                  </Accordion>
                                ) : (
                                  <p className="text-sm text-muted-foreground">No sections found in this analysis.</p>
                                )}
                              </CardContent>
                            </Card>
                          </TabsContent>

                          <TabsContent value="keypoints" className="mt-0">
                            <Card className="rounded-none border-t-0">
                              <CardContent className="p-5">
                                {Array.isArray(selectedPaper.analysis?.key_points) && selectedPaper.analysis.key_points.length > 0 ? (
                                  <div className="space-y-3">
                                    {selectedPaper.analysis.key_points.map((kp, idx) => (
                                      <div key={idx} className="border border-border p-3 space-y-2">
                                        <p className="text-sm leading-relaxed">{kp?.point ?? ''}</p>
                                        <div className="flex items-center gap-2">
                                          <CategoryBadge category={kp?.category ?? ''} />
                                          <ImportanceBadge importance={kp?.importance ?? ''} />
                                        </div>
                                      </div>
                                    ))}
                                  </div>
                                ) : (
                                  <p className="text-sm text-muted-foreground">No key points found.</p>
                                )}
                              </CardContent>
                            </Card>
                          </TabsContent>

                          <TabsContent value="citations" className="mt-0">
                            <Card className="rounded-none border-t-0">
                              <CardContent className="p-5">
                                {Array.isArray(selectedPaper.analysis?.citations) && selectedPaper.analysis.citations.length > 0 ? (
                                  <ScrollArea className="h-[500px]">
                                    <div className="space-y-2 pr-4">
                                      {selectedPaper.analysis.citations.map((cit, idx) => (
                                        <div key={idx} className="border border-border p-3 flex items-start justify-between gap-3 group/cite">
                                          <div className="min-w-0 font-mono text-xs leading-relaxed">
                                            <span className="text-muted-foreground">{cit?.authors ?? 'Unknown'}</span>
                                            {' '}({cit?.year ?? 'n.d.'}).{' '}
                                            <span className="font-medium text-foreground">{cit?.title ?? 'Untitled'}</span>.{' '}
                                            <span className="italic text-muted-foreground">{cit?.source ?? ''}</span>.
                                          </div>
                                          <button onClick={() => handleCopyCitation(cit, idx)} className="opacity-0 group-hover/cite:opacity-100 transition-opacity flex-shrink-0 p-1 hover:text-[hsl(0,80%,45%)]">
                                            {copiedIndex === idx ? <FiCheck className="w-3.5 h-3.5 text-emerald-600" /> : <FiCopy className="w-3.5 h-3.5" />}
                                          </button>
                                        </div>
                                      ))}
                                    </div>
                                  </ScrollArea>
                                ) : (
                                  <p className="text-sm text-muted-foreground">No citations found.</p>
                                )}
                              </CardContent>
                            </Card>
                          </TabsContent>
                        </Tabs>
                      ) : (
                        <Card className="rounded-none">
                          <CardContent className="p-12 text-center space-y-3">
                            <FiFileText className="w-10 h-10 mx-auto text-muted-foreground/40" />
                            <p className="font-serif font-semibold">No analysis yet</p>
                            <p className="text-sm text-muted-foreground">Click &quot;Analyze Paper&quot; to extract sections, key points, and citations.</p>
                          </CardContent>
                        </Card>
                      )}
                    </div>
                  </div>
                ) : (
                  <div className="text-center py-16 space-y-3">
                    <FiFileText className="w-12 h-12 mx-auto text-muted-foreground/40" />
                    <p className="text-lg font-serif font-semibold">Select a paper to analyze</p>
                    <p className="text-sm text-muted-foreground">Go to the Library and click on a paper card to view its analysis.</p>
                    <Button variant="outline" onClick={() => setActiveScreen('library')} className="rounded-none text-xs uppercase tracking-wider mt-2">
                      <FiBookOpen className="w-3.5 h-3.5 mr-1.5" />
                      Go to Library
                    </Button>
                  </div>
                )}
              </div>
            )}

            {/* === CHAT SCREEN === */}
            {activeScreen === 'chat' && (
              <div className="flex flex-col h-[calc(100vh-8rem)]">
                {/* Top banner */}
                <div className="flex items-center gap-2 p-3 border border-border bg-card mb-4">
                  <FiBookOpen className="w-4 h-4 text-muted-foreground" />
                  <span className="text-xs text-muted-foreground">
                    {effectivePapers.length} paper{effectivePapers.length !== 1 ? 's' : ''} in knowledge base
                  </span>
                </div>

                {/* Chat Messages */}
                <ScrollArea className="flex-1 mb-4">
                  <div className="space-y-4 pr-4">
                    {effectiveChatMessages.length === 0 && !chatLoading && (
                      <div className="text-center py-16 space-y-3">
                        <FiMessageSquare className="w-12 h-12 mx-auto text-muted-foreground/40" />
                        <p className="text-lg font-serif font-semibold">Ask a research question</p>
                        <p className="text-sm text-muted-foreground">Query your uploaded papers using natural language. The AI will search across all documents and cite sources.</p>
                      </div>
                    )}

                    {effectiveChatMessages.map((msg, idx) => (
                      <div key={idx} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                        <div className={`max-w-[80%] ${msg.role === 'user' ? 'bg-primary text-primary-foreground p-3' : 'border border-border p-4 bg-card'}`}>
                          {msg.role === 'user' ? (
                            <p className="text-sm leading-relaxed">{msg.content}</p>
                          ) : (
                            <div className="space-y-3">
                              {renderMarkdown(msg.content ?? '')}

                              {/* Sources */}
                              {Array.isArray(msg.sources) && msg.sources.length > 0 && (
                                <div className="mt-3 pt-3 border-t border-border space-y-2">
                                  <p className="text-[10px] uppercase tracking-wider text-muted-foreground font-sans">Sources</p>
                                  {msg.sources.map((src, sIdx) => (
                                    <div key={sIdx} className="border border-border p-2 bg-muted/30">
                                      <p className="text-xs font-medium">{src?.paper_title ?? 'Unknown paper'}</p>
                                      <p className="text-[10px] text-muted-foreground font-mono">{src?.page_reference ?? ''}</p>
                                      {src?.relevant_quote && (
                                        <p className="text-xs text-muted-foreground italic mt-1 border-l-2 border-[hsl(0,80%,45%)] pl-2">&quot;{src.relevant_quote}&quot;</p>
                                      )}
                                    </div>
                                  ))}
                                </div>
                              )}

                              {/* Follow-up questions */}
                              {Array.isArray(msg.follow_up_questions) && msg.follow_up_questions.length > 0 && (
                                <div className="mt-3 pt-3 border-t border-border">
                                  <p className="text-[10px] uppercase tracking-wider text-muted-foreground font-sans mb-2">Follow-up Questions</p>
                                  <div className="flex flex-wrap gap-1.5">
                                    {msg.follow_up_questions.map((q, qIdx) => (
                                      <button key={qIdx} onClick={() => handleSendChat(q)} className="text-xs border border-border px-2.5 py-1 hover:bg-muted transition-colors text-left">
                                        {q}
                                      </button>
                                    ))}
                                  </div>
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      </div>
                    ))}

                    {chatLoading && (
                      <div className="flex justify-start">
                        <div className="border border-border p-4 bg-card space-y-2">
                          <div className="flex items-center gap-1.5">
                            <div className="w-1.5 h-1.5 bg-muted-foreground rounded-full animate-bounce" style={{ animationDelay: '0ms' }} />
                            <div className="w-1.5 h-1.5 bg-muted-foreground rounded-full animate-bounce" style={{ animationDelay: '150ms' }} />
                            <div className="w-1.5 h-1.5 bg-muted-foreground rounded-full animate-bounce" style={{ animationDelay: '300ms' }} />
                          </div>
                          <p className="text-[10px] text-muted-foreground">Searching knowledge base...</p>
                        </div>
                      </div>
                    )}

                    {chatError && (
                      <div className="flex items-center gap-2 p-3 border border-[hsl(0,80%,45%)]/30 bg-[hsl(0,80%,45%)]/5 text-sm">
                        <FiAlertCircle className="w-4 h-4 text-[hsl(0,80%,45%)] flex-shrink-0" />
                        <span>{chatError}</span>
                        <button onClick={() => setChatError(null)} className="ml-auto"><FiX className="w-3.5 h-3.5" /></button>
                      </div>
                    )}

                    <div ref={chatEndRef} />
                  </div>
                </ScrollArea>

                {/* Suggested Questions */}
                {effectiveChatMessages.length === 0 && (
                  <div className="flex flex-wrap gap-1.5 mb-3">
                    {['Summarize findings on attention mechanisms', 'What methodology was used?', 'Compare approaches to pre-training', 'What are the limitations?'].map((q, qIdx) => (
                      <button key={qIdx} onClick={() => handleSendChat(q)} className="text-xs border border-border px-3 py-1.5 hover:bg-muted transition-colors">
                        {q}
                      </button>
                    ))}
                  </div>
                )}

                {/* Chat Input */}
                <div className="flex gap-2">
                  <Input value={chatInput} onChange={(e) => setChatInput(e.target.value)} placeholder="Ask a question about your research papers..." className="rounded-none flex-1" onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleSendChat() } }} disabled={chatLoading} />
                  <Button onClick={() => handleSendChat()} disabled={chatLoading || !chatInput.trim()} className="rounded-none">
                    {chatLoading ? <FiLoader className="w-4 h-4 animate-spin" /> : <FiSend className="w-4 h-4" />}
                  </Button>
                </div>
              </div>
            )}

            {/* === COMPARE SCREEN === */}
            {activeScreen === 'compare' && (
              <div className="space-y-6">
                {/* Paper Selector */}
                <Card className="rounded-none">
                  <CardHeader className="p-5 pb-3">
                    <CardTitle className="text-sm font-serif tracking-tight">Select Papers to Compare</CardTitle>
                    <CardDescription className="text-xs">Choose 2-4 papers from your library for comparative analysis.</CardDescription>
                  </CardHeader>
                  <CardContent className="p-5 pt-0">
                    {effectivePapers.length > 0 ? (
                      <div className="space-y-2">
                        {effectivePapers.map((paper) => (
                          <label key={paper.id} className={`flex items-center gap-3 p-2.5 border cursor-pointer transition-colors ${selectedPaperIds.includes(paper.id) ? 'border-foreground bg-muted/30' : 'border-border hover:bg-muted/20'}`}>
                            <Checkbox checked={selectedPaperIds.includes(paper.id)} onCheckedChange={() => toggleComparePaper(paper.id)} />
                            <div className="min-w-0 flex-1">
                              <p className="text-sm font-medium truncate">{paper.title}</p>
                              <p className="text-[10px] text-muted-foreground font-mono">{paper.fileName}</p>
                            </div>
                            <StatusBadge status={paper.status} />
                          </label>
                        ))}
                      </div>
                    ) : (
                      <p className="text-sm text-muted-foreground">No papers uploaded yet. Upload papers in the Library first.</p>
                    )}

                    <div className="mt-4 flex items-center justify-between">
                      <span className="text-xs text-muted-foreground">{selectedPaperIds.length} of 4 papers selected</span>
                      <Button onClick={handleCompare} disabled={comparing || selectedPaperIds.length < 2} className="rounded-none text-xs uppercase tracking-wider">
                        {comparing ? (
                          <>
                            <FiLoader className="w-3.5 h-3.5 mr-1.5 animate-spin" />
                            Comparing...
                          </>
                        ) : (
                          <>
                            <FiGitMerge className="w-3.5 h-3.5 mr-1.5" />
                            Compare Papers
                          </>
                        )}
                      </Button>
                    </div>
                  </CardContent>
                </Card>

                {compareError && (
                  <div className="flex items-center gap-2 p-3 border border-[hsl(0,80%,45%)]/30 bg-[hsl(0,80%,45%)]/5 text-sm">
                    <FiAlertCircle className="w-4 h-4 text-[hsl(0,80%,45%)] flex-shrink-0" />
                    <span>{compareError}</span>
                    <button onClick={() => setCompareError(null)} className="ml-auto"><FiX className="w-3.5 h-3.5" /></button>
                  </div>
                )}

                {comparing && (
                  <Card className="rounded-none">
                    <CardContent className="p-5">
                      <SkeletonAnalysis />
                    </CardContent>
                  </Card>
                )}

                {/* Comparison Results */}
                {!comparing && effectiveComparison && (
                  <div className="space-y-6">
                    {/* Themes */}
                    {Array.isArray(effectiveComparison.themes) && effectiveComparison.themes.length > 0 && (
                      <div className="space-y-3">
                        <h3 className="font-serif font-semibold text-base tracking-tight flex items-center gap-2" style={{ letterSpacing: '-0.02em' }}>
                          <span className="w-2 h-2 bg-foreground" />
                          Themes
                        </h3>
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                          {effectiveComparison.themes.map((theme, idx) => (
                            <Card key={idx} className="rounded-none">
                              <CardContent className="p-4 space-y-2">
                                <p className="text-sm font-semibold font-serif">{theme?.theme_name ?? 'Unnamed Theme'}</p>
                                <p className="text-xs leading-relaxed text-muted-foreground">{theme?.description ?? ''}</p>
                                {Array.isArray(theme?.papers_addressing) && theme.papers_addressing.length > 0 && (
                                  <div className="flex flex-wrap gap-1 pt-1">
                                    {theme.papers_addressing.map((p, pIdx) => (
                                      <Badge key={pIdx} variant="secondary" className="rounded-none text-[9px]">{p}</Badge>
                                    ))}
                                  </div>
                                )}
                              </CardContent>
                            </Card>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Consensus Points */}
                    {Array.isArray(effectiveComparison.consensus_points) && effectiveComparison.consensus_points.length > 0 && (
                      <div className="space-y-3">
                        <h3 className="font-serif font-semibold text-base tracking-tight flex items-center gap-2" style={{ letterSpacing: '-0.02em' }}>
                          <span className="w-2 h-2 bg-emerald-600" />
                          Consensus Points
                        </h3>
                        <div className="space-y-3">
                          {effectiveComparison.consensus_points.map((cp, idx) => (
                            <Card key={idx} className="rounded-none border-l-2 border-l-emerald-600">
                              <CardContent className="p-4 space-y-2">
                                <p className="text-sm font-medium">{cp?.point ?? ''}</p>
                                <p className="text-xs text-muted-foreground leading-relaxed">{cp?.evidence ?? ''}</p>
                                {Array.isArray(cp?.supporting_papers) && cp.supporting_papers.length > 0 && (
                                  <div className="flex flex-wrap gap-1 pt-1">
                                    {cp.supporting_papers.map((sp, spIdx) => (
                                      <Badge key={spIdx} variant="outline" className="rounded-none text-[9px] border-emerald-600/40 text-emerald-700">{sp}</Badge>
                                    ))}
                                  </div>
                                )}
                              </CardContent>
                            </Card>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Contradictions */}
                    {Array.isArray(effectiveComparison.contradictions) && effectiveComparison.contradictions.length > 0 && (
                      <div className="space-y-3">
                        <h3 className="font-serif font-semibold text-base tracking-tight flex items-center gap-2" style={{ letterSpacing: '-0.02em' }}>
                          <span className="w-2 h-2 bg-[hsl(0,80%,45%)]" />
                          Contradictions
                        </h3>
                        <div className="space-y-3">
                          {effectiveComparison.contradictions.map((ct, idx) => (
                            <Card key={idx} className="rounded-none border-l-2 border-l-[hsl(0,80%,45%)]">
                              <CardContent className="p-4 space-y-3">
                                <p className="text-sm font-semibold">{ct?.topic ?? 'Unnamed topic'}</p>
                                {Array.isArray(ct?.positions) && ct.positions.length > 0 && (
                                  <div className="space-y-2">
                                    {ct.positions.map((pos, pIdx) => (
                                      <div key={pIdx} className="border border-border p-2 bg-[hsl(0,80%,45%)]/3">
                                        <p className="text-[10px] uppercase tracking-wider text-muted-foreground mb-0.5 font-sans">{pos?.paper ?? 'Unknown'}</p>
                                        <p className="text-xs leading-relaxed">{pos?.position ?? ''}</p>
                                      </div>
                                    ))}
                                  </div>
                                )}
                              </CardContent>
                            </Card>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Research Gaps */}
                    {Array.isArray(effectiveComparison.research_gaps) && effectiveComparison.research_gaps.length > 0 && (
                      <div className="space-y-3">
                        <h3 className="font-serif font-semibold text-base tracking-tight flex items-center gap-2" style={{ letterSpacing: '-0.02em' }}>
                          <span className="w-2 h-2 bg-blue-600" />
                          Research Gaps
                        </h3>
                        <div className="space-y-3">
                          {effectiveComparison.research_gaps.map((rg, idx) => (
                            <Card key={idx} className="rounded-none border-l-2 border-l-blue-600">
                              <CardContent className="p-4 space-y-2">
                                <p className="text-sm font-semibold">{rg?.gap ?? ''}</p>
                                <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                                  <div>
                                    <p className="text-[10px] uppercase tracking-wider text-muted-foreground mb-1 font-sans">Significance</p>
                                    <p className="leading-relaxed text-muted-foreground">{rg?.significance ?? ''}</p>
                                  </div>
                                  <div>
                                    <p className="text-[10px] uppercase tracking-wider text-muted-foreground mb-1 font-sans">Potential Direction</p>
                                    <p className="leading-relaxed text-muted-foreground">{rg?.potential_research_direction ?? ''}</p>
                                  </div>
                                </div>
                              </CardContent>
                            </Card>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Empty comparison results */}
                    {(!Array.isArray(effectiveComparison.themes) || effectiveComparison.themes.length === 0) &&
                     (!Array.isArray(effectiveComparison.consensus_points) || effectiveComparison.consensus_points.length === 0) &&
                     (!Array.isArray(effectiveComparison.contradictions) || effectiveComparison.contradictions.length === 0) &&
                     (!Array.isArray(effectiveComparison.research_gaps) || effectiveComparison.research_gaps.length === 0) && (
                      <Card className="rounded-none">
                        <CardContent className="p-8 text-center">
                          <p className="text-sm text-muted-foreground">No comparison results available.</p>
                        </CardContent>
                      </Card>
                    )}
                  </div>
                )}

                {/* Empty state when no comparison */}
                {!comparing && !effectiveComparison && (
                  <div className="text-center py-12 space-y-3">
                    <FiGitMerge className="w-12 h-12 mx-auto text-muted-foreground/40" />
                    <p className="text-lg font-serif font-semibold">Compare your research papers</p>
                    <p className="text-sm text-muted-foreground">Select 2-4 papers above and click Compare to identify themes, consensus, contradictions, and research gaps.</p>
                  </div>
                )}
              </div>
            )}
          </div>
        </main>
      </div>
    </ErrorBoundary>
  )
}
