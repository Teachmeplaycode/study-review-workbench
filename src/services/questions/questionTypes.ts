import { READING_WRITING_QUESTION_TYPES, type ParsedQuestion, type QuestionType, type ReadingWritingQuestionType } from '../../types'

export function isReadingWritingQuestionType(type: string | undefined): type is ReadingWritingQuestionType {
  return READING_WRITING_QUESTION_TYPES.some((candidate) => candidate === type)
}

// Keep banks and in-progress rounds created with the early grouped type usable.
export function restoreQuestionType<T extends ParsedQuestion>(question: T): T {
  if (String(question.type) !== 'english') return question
  const { english, ...rest } = question as T & { english?: { kind?: string; acceptedAnswers?: string[][] } }
  const kind = english?.kind
  const type = kind === 'cloze' ? 'passage_cloze' : isReadingWritingQuestionType(kind) ? kind : question.options.length >= 2 ? 'reading' : 'writing'
  const sourceType = 'sourceType' in rest && String(rest.sourceType) === 'english' ? { sourceType: type } : {}
  return { ...rest, ...sourceType, type, blankAnswers: english?.acceptedAnswers ?? question.blankAnswers } as T
}

export function restorePracticeTypes(types: QuestionType[]): QuestionType[] {
  return [...new Set(types.flatMap((type) => String(type) === 'english' ? READING_WRITING_QUESTION_TYPES : [type]))]
}
