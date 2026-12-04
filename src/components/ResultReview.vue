<script setup lang="ts">
import { computed } from 'vue'
import { CheckCircle2, Eye, RotateCcw, XCircle } from 'lucide-vue-next'
import type { GradeStatus, GradedQuestion } from '../types'
import { isReadingWritingQuestionType } from '../services/questions/questionTypes'
import { isChoiceQuestion, isVisualOnlyQuestion } from '../services/questions/visualQuestion'
import { canSelfAssessResult, isScoreIncluded } from '../services/grading/grader'
import QuestionVisualImage from './QuestionVisualImage.vue'
import ReadingPassage from './ReadingPassage.vue'
import QuestionReferenceLink from './QuestionReferenceLink.vue'
import CodeRunPanel from './CodeRunPanel.vue'
import CodeReviewPanel from './CodeReviewPanel.vue'

const props = defineProps<{
  result: GradedQuestion
  index: number
  showAnswer: boolean
  assetUrl?: string
}>()

const emit = defineEmits<{
  selfAssess: [questionId: string, status: 'correct' | 'review' | 'wrong']
}>()

const visualOnly = computed(() => isVisualOnlyQuestion(props.result.question))
const canSelfAssess = computed(() => canSelfAssessResult(props.result))
const type = computed(() => props.result.question.type)
const readingEvidence = computed(() => {
  const evidence = props.result.question.readingEvidence?.trim()
  if (type.value === 'reading' && evidence !== props.result.question.explanation?.trim()) return evidence
})
const readingWritingType = computed(() => isReadingWritingQuestionType(type.value))
const referenceLabel = computed(() => type.value === 'translation' ? '参考译文' : type.value === 'writing' ? '参考范文' : '标准答案')
const selfAssessmentText = computed(() => {
  if (visualOnly.value) return '图片题暂不自动评分，请按实际掌握情况标记。'
  if (type.value === 'translation') return '对照参考译文，核对原意、措辞和语法后标记掌握情况。'
  if (type.value === 'writing') return '对照范文和评分要点，从内容、结构和语言表达自评。'
  if (type.value === 'reading') return '核对参考答案和文章依据后标记掌握情况。'
  if (readingWritingType.value) return '核对参考答案后标记掌握情况。'
  return '请对照参考答案标记掌握情况。简答题的文本估分可在此修正。'
})
const codeParts = computed(() => {
  const text = props.result.expectedAnswer
  const parts: { code: boolean; text: string }[] = []
  let cursor = 0
  for (const match of text.matchAll(/```[^\n]*\n([\s\S]*?)```/g)) {
    if (match.index > cursor) parts.push({ code: false, text: text.slice(cursor, match.index).trim() })
    parts.push({ code: true, text: match[1].trimEnd() })
    cursor = match.index + match[0].length
  }
  if (cursor < text.length) parts.push({ code: parts.length === 0, text: text.slice(cursor).trim() })
  return parts.filter((part) => part.text)
})

function answerText(value: string | string[]): string {
  return Array.isArray(value) ? value.join(' / ') : value
}

function statusLabel(status: GradeStatus): string {
  if (canSelfAssess.value && (readingWritingType.value || visualOnly.value || type.value === 'code' || !props.result.question.answer.trim())) {
    const visualLabels = {
      correct: '已掌握',
      partial: '部分掌握',
      review: '待自评',
      wrong: '未掌握',
    }
    return visualLabels[status]
  }

  const labels = {
    correct: '正确',
    partial: '部分正确',
    review: '待复核',
    wrong: '错误',
  }
  return labels[status]
}

function answerLabels(value: string | string[]): string[] {
  return answerText(value)
    .split(/[、,，/;\s]+/)
    .map((item) => item.trim().toUpperCase())
    .filter(Boolean)
}

function isUserOption(label: string): boolean {
  return answerLabels(props.result.userAnswer).includes(label.toUpperCase())
}

function isExpectedOption(label: string): boolean {
  return answerLabels(props.result.expectedAnswer).includes(label.toUpperCase())
}
</script>

<template>
  <article class="result-review" :class="props.result.status">
    <header>
      <span class="mono">{{ String(props.index + 1).padStart(2, '0') }}</span>
      <strong>{{ statusLabel(props.result.status) }}</strong>
      <span v-if="canSelfAssess && !isScoreIncluded(props.result)">自评</span>
      <span v-else>{{ Math.round(props.result.score * 100) }} 分</span>
    </header>

    <ReadingPassage v-if="type === 'reading' && props.result.question.passage?.trim()" :passage="props.result.question.passage" />
    <h3 :class="{ 'reading-stem': type === 'reading' }">{{ props.result.question.stem }}</h3>

    <QuestionVisualImage
      v-if="props.result.question.visual && props.assetUrl"
      :visual="props.result.question.visual"
      :asset-url="props.assetUrl"
    />

    <div v-if="canSelfAssess" class="self-assess-panel">
      <p>{{ selfAssessmentText }}</p>
      <div class="self-assess-actions">
        <button type="button" :class="{ active: props.result.status === 'correct' }" @click="emit('selfAssess', props.result.question.id, 'correct')">
          <CheckCircle2 :size="15" /> 掌握
        </button>
        <button type="button" :class="{ active: props.result.status === 'review' }" @click="emit('selfAssess', props.result.question.id, 'review')">
          <RotateCcw :size="15" /> 待复习
        </button>
        <button type="button" :class="{ active: props.result.status === 'wrong' }" @click="emit('selfAssess', props.result.question.id, 'wrong')">
          <XCircle :size="15" /> 未掌握
        </button>
      </div>
    </div>

    <CodeRunPanel v-if="result.codeResult" :result="result.codeResult" />
    <CodeReviewPanel v-if="result.codeReview" :review="result.codeReview" compact />

    <template v-if="!visualOnly">
      <div v-if="props.showAnswer && props.result.question.options.length && (!readingWritingType || isChoiceQuestion(props.result.question))" class="result-options">
        <span class="result-options__label">选项</span>
        <div class="result-options__grid">
          <div
            v-for="option in props.result.question.options"
            :key="option.label"
            class="result-option"
            :class="{ user: isUserOption(option.label), expected: isExpectedOption(option.label) }"
          >
            <strong>{{ option.label }}</strong>
            <p>{{ option.text }}</p>
            <em v-if="isExpectedOption(option.label)">标准答案</em>
            <em v-else-if="isUserOption(option.label)">你的选项</em>
          </div>
        </div>
      </div>

      <div class="compare-grid">
        <section>
          <span><XCircle :size="14" /> 你的答案</span>
          <pre v-if="props.result.question.type === 'code'" class="code-answer">{{ answerText(props.result.userAnswer) || '未作答' }}</pre>
          <p v-else>{{ answerText(props.result.userAnswer) || '未作答' }}</p>
        </section>
        <section>
          <span><Eye :size="14" /> {{ referenceLabel }}</span>
          <template v-if="props.showAnswer && props.result.question.type === 'code'">
            <template v-for="(part, partIndex) in codeParts" :key="partIndex"><pre v-if="part.code" class="code-answer">{{ part.text }}</pre><p v-else>{{ part.text }}</p></template>
          </template>
          <p v-else-if="props.showAnswer">{{ props.result.expectedAnswer || '未确定参考答案，请自行复核' }}</p>
          <p v-else class="answer-hidden">答案已隐藏，点击上方“查看答案”后显示。</p>
        </section>
      </div>
      <section v-if="props.showAnswer && props.result.question.explanation" class="answer-explanation"><strong>解析</strong><p>{{ props.result.question.explanation }}</p></section>
      <section v-if="props.showAnswer && readingEvidence" class="answer-explanation"><strong>原文依据</strong><p lang="en">{{ readingEvidence }}</p></section>
      <QuestionReferenceLink v-if="props.showAnswer && props.result.question.reference" :source="props.result.question.reference" />
      <p v-if="props.showAnswer && props.result.question.answerSource === 'ai'" class="setup-hint">参考答案由 AI 生成</p>
    </template>

    <footer>{{ props.result.detail }}</footer>
  </article>
</template>

<style scoped>
.reading-stem {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
</style>
