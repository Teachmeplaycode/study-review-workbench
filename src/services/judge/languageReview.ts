import type { GradedQuestion, LanguageReview } from '../../types'
import { isChoiceQuestion, isVisualOnlyQuestion } from '../questions/visualQuestion'
import { judgeRequest } from './codeReview'

type ReviewType = 'translation' | 'writing' | 'reading' | 'short'

function reviewType(result: GradedQuestion): ReviewType | undefined {
  const { question, userAnswer } = result
  if (isVisualOnlyQuestion(question) || isChoiceQuestion(question) || typeof userAnswer !== 'string' || !userAnswer.trim()) return
  const { type } = question
  if (type === 'translation' || type === 'writing' || type === 'reading' || type === 'short') return type
}

export function needsLanguageReview(result: GradedQuestion): boolean {
  return !result.languageReview && Boolean(reviewType(result))
}

export async function requestLanguageReview(result: GradedQuestion): Promise<LanguageReview> {
  const { question, userAnswer } = result
  return judgeRequest('/api/language/review', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      type: reviewType(result),
      stem: question.stem,
      passage: question.passage,
      answer: userAnswer,
      reference: question.answer.trim().slice(0, 8000),
    }),
  })
}
