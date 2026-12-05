import type { CodeReview, CodeSubmission, GradedQuestion, GradeStatus, LanguageReview, QuizQuestion, UserAnswer } from '../../types'
import { isReadingWritingQuestionType } from '../questions/questionTypes'
import { hasMathAnswer, isMathQuestionType } from '../questions/mathResponse'
import { isChoiceQuestion, isVisualOnlyQuestion } from '../questions/visualQuestion'
import { CODE_VERDICT_LABELS } from '../judge/codeJudge'
import { jaccardSimilarity, keywordCoverage, normalizeAnswer, splitExpectedAnswer } from './normalize'
import { gradeLanguageQuestion, isLanguageObjective } from './language'

export function gradeQuiz(questions: QuizQuestion[], answers: UserAnswer[], codeSubmissions: Record<string, CodeSubmission> = {}, codeReviews: Record<string, CodeReview> = {}): GradedQuestion[] {
  const answerMap = new Map(answers.map((answer) => [answer.questionId, answer.value]))

  return questions.map((question) => {
    const userAnswer = answerMap.get(question.id) ?? emptyAnswerFor(question)
    return gradeQuestion(question, userAnswer, codeSubmissions[question.id], codeReviews[question.id])
  })
}

const REVIEW_STATUS: Record<CodeReview['verdict'], GradeStatus> = { correct: 'correct', partial: 'partial', wrong: 'wrong' }

export function gradeQuestion(question: QuizQuestion, userAnswer: string | string[], submission?: CodeSubmission, review?: CodeReview): GradedQuestion {
  if (isMathQuestionType(question.type)) {
    return { question, userAnswer, expectedAnswer: question.answer, score: 0, status: 'review',
      detail: hasMathAnswer(question.type, userAnswer) ? '等待视觉模型判题' : '未提交作答' }
  }

  if (isVisualOnlyQuestion(question)) {
    return gradeVisual(question, userAnswer)
  }

  if (isReadingWritingQuestionType(question.type)) {
    if (!isChoiceQuestion(question)) return gradeLanguageQuestion(question, userAnswer)
    if (hasLanguageChoiceKey(question)) return gradeExact(question, userAnswer)
    return { question, userAnswer, expectedAnswer: question.answer, score: 0, status: 'review', detail: '缺少有效的选项答案，请复核' }
  }

  if (question.type === 'code') {
    const judged = question.programming?.tests.length && submission?.source === userAnswer && submission.result.total ? submission : undefined
    if (judged) {
      const { result, language } = judged
      return { question, userAnswer, expectedAnswer: question.answer, codeResult: result, codeLanguage: language,
        status: result.verdict === 'accepted' ? 'correct' : result.passed ? 'partial' : 'wrong', score: result.passed / result.total,
        detail: `${CODE_VERDICT_LABELS[result.verdict]} · ${result.passed}/${result.total} 个用例` }
    }
    if (!question.programming?.tests.length && review && review.source === userAnswer) {
      return { question, userAnswer, expectedAnswer: question.answer, codeReview: review, status: REVIEW_STATUS[review.verdict],
        score: review.score / 100, detail: `AI 评判 ${review.score} 分 · ${review.summary}` }
    }
    return { question, userAnswer, expectedAnswer: question.answer, score: 0, status: 'review', detail: '对照参考代码和运行结果自评' }
  }

  if (!question.answer.trim()) {
    return { question, userAnswer, expectedAnswer: question.answer, score: 0, status: 'review',
      detail: '缺少标准答案，请自行复核' }
  }

  if (question.type === 'choice' || question.type === 'true_false') {
    return gradeExact(question, userAnswer)
  }

  if (question.type === 'blank' || question.type === 'cloze') {
    return gradeBlank(question, userAnswer)
  }

  return gradeShort(question, userAnswer)
}

export function summarizeScore(results: GradedQuestion[]): number {
  const scorable = results.filter(isScoreIncluded)
  if (scorable.length === 0) return 0
  const score = scorable.reduce((sum, result) => sum + result.score, 0) / scorable.length
  return Math.round(score * 100)
}

export function applyLanguageReview(result: GradedQuestion, review: LanguageReview) {
  result.languageReview = review
  result.expectedAnswer = result.expectedAnswer.trim() || review.referenceAnswer
  result.score = review.score / 100
  result.status = review.score >= 85 ? 'correct' : review.score >= 45 ? 'partial' : 'wrong'
  result.detail = `AI 判题 · ${review.summary}`
}

export function isScoreIncluded(result: GradedQuestion): boolean {
  const { question, codeResult } = result
  if (isVisualOnlyQuestion(question)) return false
  if (result.languageReview) return true
  if (isMathQuestionType(question.type)) return false
  if (question.type === 'code') return Boolean(codeResult?.total || result.codeReview)
  if (isReadingWritingQuestionType(question.type)) return isChoiceQuestion(question) ? hasLanguageChoiceKey(question) : isLanguageObjective(question)
  return Boolean(question.answer.trim())
}

export function canSelfAssessResult(result: GradedQuestion): boolean {
  const { question, codeResult } = result
  if (result.languageReview) return false
  if (isMathQuestionType(question.type)) return hasMathAnswer(question.type, result.userAnswer)
  if (isReadingWritingQuestionType(question.type)) return !isScoreIncluded(result)
  return !codeResult && (isVisualOnlyQuestion(question) || question.type === 'code' || question.type === 'short' || !question.answer.trim())
}

function hasLanguageChoiceKey(question: QuizQuestion): boolean {
  const labels = new Set(question.options.map((option) => option.label.trim().toUpperCase()))
  const answer = normalizeAnswer(question.answer)
  return labels.size >= 2 && /^[A-H]+$/i.test(answer) && [...answer].every((label) => labels.has(label.toUpperCase()))
}

function gradeVisual(question: QuizQuestion, userAnswer: string | string[]): GradedQuestion {
  return {
    question,
    userAnswer,
    expectedAnswer: '',
    score: 0,
    status: 'review',
    detail: '图片题暂不自动评分，请在复盘页自评。',
  }
}

function gradeExact(question: QuizQuestion, userAnswer: string | string[]): GradedQuestion {
  const normalize = (value: string) => isChoiceQuestion(question)
    ? Array.from(new Set(normalizeAnswer(value))).sort().join('')
    : normalizeAnswer(value).replace(/^(true|正确|对|t)$/, '√').replace(/^(false|错误|错|f|x)$/, '×')
  const actual = normalize(answerToText(userAnswer))
  const expected = normalize(question.answer)
  const score = actual && actual === expected ? 1 : 0

  return {
    question,
    userAnswer,
    expectedAnswer: question.answer,
    score,
    status: score === 1 ? 'correct' : 'wrong',
    detail: score === 1 ? '答案完全匹配' : '选项与标准答案不一致',
  }
}

function gradeBlank(question: QuizQuestion, userAnswer: string | string[]): GradedQuestion {
  if (question.type === 'blank' && question.blankAnswers?.length) {
    const groups = question.blankAnswers
    const actual = Array.isArray(userAnswer) ? userAnswer : [userAnswer]
    const matches = groups.filter((aliases, index) => aliases.some((alias) => Boolean(actual[index]?.trim()) && normalizeAnswer(alias) === normalizeAnswer(actual[index]))).length
    const score = matches / groups.length
    return { question, userAnswer, expectedAnswer: groups.map((aliases) => aliases.join(' / ')).join('；'), score, status: statusFromScore(score), detail: `命中 ${matches}/${groups.length} 个空` }
  }
  const expectedItems = question.type === 'cloze' && question.cloze
    ? question.cloze.blanks.map((blank) => blank.answer)
    : splitExpectedAnswer(question.answer)

  const actualItems = Array.isArray(userAnswer) ? userAnswer : splitExpectedAnswer(userAnswer)
  const matches = expectedItems.filter((expected, index) => {
    const actual = actualItems[index] ?? ''
    return normalizeAnswer(actual) === normalizeAnswer(expected)
  }).length
  const score = expectedItems.length === 0 ? 0 : matches / expectedItems.length

  return {
    question,
    userAnswer,
    expectedAnswer: expectedItems.join(' / ') || question.answer,
    score,
    status: statusFromScore(score),
    detail: `命中 ${matches}/${expectedItems.length} 个空`,
  }
}

function gradeShort(question: QuizQuestion, userAnswer: string | string[]): GradedQuestion {
  const actual = answerToText(userAnswer)
  const similarity = jaccardSimilarity(question.answer, actual)
  const coverage = keywordCoverage(question.answer, actual)
  const coverageBonus = coverage >= 0.5 ? 0.04 : 0
  const balancedBonus = similarity >= 0.25 && coverage >= 0.25 ? 0.08 : 0
  const score = Math.min(1, similarity * 0.25 + coverage * 0.75 + coverageBonus + balancedBonus)

  return {
    question,
    userAnswer,
    expectedAnswer: question.answer,
    score,
    status: statusFromScore(score),
    detail: `文本相似度 ${Math.round(similarity * 100)}%，关键词覆盖 ${Math.round(coverage * 100)}%`,
  }
}

function emptyAnswerFor(question: QuizQuestion): string | string[] {
  if (question.type === 'cloze') return question.cloze?.blanks.map(() => '') ?? []
  return ''
}

function answerToText(answer: string | string[]): string {
  return Array.isArray(answer) ? answer.join(' ') : answer
}

function statusFromScore(score: number): GradeStatus {
  if (score >= 0.85) return 'correct'
  if (score >= 0.45) return 'partial'
  if (score > 0) return 'review'
  return 'wrong'
}
