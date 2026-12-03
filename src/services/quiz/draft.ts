import type { QuizDraft } from '../../types'
import { readLocal, removeLocal, writeLocal } from '../db/browserStorage'
import { restorePracticeTypes, restoreQuestionType } from '../questions/questionTypes'

const DRAFT_KEY = 'review.quiz-draft'

export function readQuizDraft(): QuizDraft | null {
  try {
    const value = JSON.parse(readLocal(DRAFT_KEY) ?? 'null') as QuizDraft | null
    if (!value || !Array.isArray(value.questions) || !value.questions.length || !value.answers || !value.config) return null
    return {
      ...value,
      questions: value.questions.map(restoreQuestionType),
      config: { ...value.config, types: restorePracticeTypes(value.config.types) },
    }
  } catch {
    return null
  }
}

export function writeQuizDraft(draft: QuizDraft): boolean {
  try {
    return writeLocal(DRAFT_KEY, JSON.stringify(draft))
  } catch {
    return false
  }
}

export function clearQuizDraft() {
  removeLocal(DRAFT_KEY)
}
