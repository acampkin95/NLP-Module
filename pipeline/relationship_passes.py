#!/usr/bin/env python3
"""
Relationship and Diarization Pipeline Passes

Passes for speaker diarization and relationship tracking.
"""

from typing import Any, Dict, Optional
from datetime import datetime
import logging

from pipeline.base_pass import BasePass
from nlp_core.speaker_diarization import SpeakerDiarizationAnalyzer
from nlp_core.relationship_tracker import RelationshipTracker

logger = logging.getLogger(__name__)


class SpeakerDiarizationPass(BasePass):
    """
    Pass 37: Speaker Diarization Analysis

    Identifies speakers in conversations and analyzes turn-taking patterns.
    """

    pass_number = 37
    pass_name = "Speaker Diarization"
    description = "Identify speakers and analyze conversation dynamics"

    def __init__(self):
        super().__init__()
        self.analyzer = SpeakerDiarizationAnalyzer()

    def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute speaker diarization analysis"""
        try:
            text = input_data.get('input_text', '')
            timestamp_str = input_data.get('timestamp')
            timestamp = None

            if timestamp_str:
                try:
                    timestamp = datetime.fromisoformat(timestamp_str)
                except ValueError:
                    logger.warning(f"Could not parse timestamp: {timestamp_str}")

            # Perform diarization
            result = self.analyzer.analyze(
                text=text,
                audio_metadata=input_data.get('audio_metadata'),
                speaker_hints=input_data.get('expected_speakers')
            )

            # Convert to output format
            output = {
                'total_speakers': result.total_speakers,
                'speaker_roles': result.speaker_roles,
                'conversation_dynamics': result.conversation_dynamics,
                'turn_taking_patterns': result.turn_taking_patterns,
                'speaking_time_distribution': result.speaking_time_by_speaker,
                'speaker_turns': [
                    {
                        'speaker_id': turn.speaker_id,
                        'text': turn.text,
                        'word_count': turn.word_count,
                        'role': turn.role
                    }
                    for turn in result.speaker_turns
                ],
                'overlap_periods': result.overlap_periods,
                'confidence': result.confidence,
                'success': True
            }

            return output

        except Exception as e:
            logger.error(f"Speaker diarization failed: {e}")
            return {
                'error': str(e),
                'success': False
            }


class RelationshipTrackingPass(BasePass):
    """
    Pass 38: Relationship Tracking

    Extracts and tracks relationships between entities across text.
    """

    pass_number = 38
    pass_name = "Relationship Tracking"
    description = "Track relationships between entities and people"

    def __init__(self):
        super().__init__()
        self.tracker = RelationshipTracker()

    def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute relationship tracking analysis"""
        try:
            text = input_data.get('input_text', '')
            timestamp_str = input_data.get('timestamp')
            timestamp = None

            if timestamp_str:
                try:
                    timestamp = datetime.fromisoformat(timestamp_str)
                except ValueError:
                    logger.warning(f"Could not parse timestamp: {timestamp_str}")

            # Perform relationship tracking
            result = self.tracker.analyze(
                text=text,
                conversation_history=input_data.get('conversation_history'),
                timestamp=timestamp
            )

            # Convert to output format
            output = {
                'entities': {
                    name: {
                        'name': entity.name,
                        'type': entity.entity_type,
                        'mentions': entity.mentions,
                        'aliases': list(entity.aliases)
                    }
                    for name, entity in result.entities.items()
                },
                'relationships': [
                    {
                        'source': rel.source_entity,
                        'target': rel.target_entity,
                        'type': rel.relationship_type,
                        'strength': rel.strength,
                        'evidence_count': len(rel.evidence)
                    }
                    for rel in result.relationships
                ],
                'relationship_network': result.relationship_network,
                'relationship_type_distribution': dict(result.relationship_types),
                'strongest_relationships': [
                    {
                        'source': rel.source_entity,
                        'target': rel.target_entity,
                        'type': rel.relationship_type,
                        'strength': rel.strength
                    }
                    for rel in result.strongest_relationships
                ],
                'conflict_pairs': result.conflict_pairs,
                'affinity_groups': result.affinity_groups,
                'temporal_evolution': result.temporal_evolution,
                'confidence': result.confidence,
                'success': True
            }

            return output

        except Exception as e:
            logger.error(f"Relationship tracking failed: {e}")
            return {
                'error': str(e),
                'success': False
            }


class RelationshipAnalysisPass(BasePass):
    """
    Pass 39: Relationship Analysis and Insights

    Provides higher-level insights from relationship data.
    """

    pass_number = 39
    pass_name = "Relationship Analysis"
    description = "Analyze relationship patterns and provide insights"

    def __init__(self):
        super().__init__()
        self.pass_dependencies = [38]  # Depends on RelationshipTrackingPass

    def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate relationship insights"""
        try:
            # Get relationship data from previous pass
            rel_data = input_data.get('pass_38_results', {})

            if not rel_data.get('success'):
                return {
                    'error': 'Relationship tracking data not available',
                    'success': False
                }

            # Generate insights
            insights = self._generate_insights(rel_data)

            output = {
                'key_relationships': insights['key_relationships'],
                'central_entities': insights['central_entities'],
                'relationship_themes': insights['relationship_themes'],
                'interaction_dynamics': insights['interaction_dynamics'],
                'recommendations': insights['recommendations'],
                'summary': insights['summary'],
                'success': True
            }

            return output

        except Exception as e:
            logger.error(f"Relationship analysis failed: {e}")
            return {
                'error': str(e),
                'success': False
            }

    def _generate_insights(self, rel_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate relationship insights"""
        insights = {}

        # Key relationships (strongest and most frequent)
        strongest = rel_data.get('strongest_relationships', [])[:5]
        insights['key_relationships'] = [
            {
                'entities': f"{rel['source']} → {rel['target']}",
                'relationship': rel['type'],
                'strength': rel['strength']
            }
            for rel in strongest
        ]

        # Central entities (most connections)
        network = rel_data.get('relationship_network', {})
        centrality = {
            entity: len(connections)
            for entity, connections in network.items()
        }
        central_entities = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:5]
        insights['central_entities'] = [
            {'entity': ent, 'connections': count}
            for ent, count in central_entities
        ]

        # Relationship themes
        rel_types = rel_data.get('relationship_type_distribution', {})
        themes = []
        if rel_types.get('WORKS_FOR', 0) > 0:
            themes.append('Professional hierarchy')
        if rel_types.get('FRIEND_OF', 0) > 0:
            themes.append('Social connections')
        if rel_types.get('CONFLICT_WITH', 0) > 0:
            themes.append('Conflicts or disagreements')
        if rel_types.get('FAMILY_OF', 0) > 0:
            themes.append('Family relationships')

        insights['relationship_themes'] = themes

        # Interaction dynamics
        conflicts = rel_data.get('conflict_pairs', [])
        affinity = rel_data.get('affinity_groups', [])

        insights['interaction_dynamics'] = {
            'conflict_count': len(conflicts),
            'collaborative_groups': len(affinity),
            'overall_tone': self._determine_overall_tone(rel_types)
        }

        # Recommendations
        recommendations = []
        if len(conflicts) > 0:
            recommendations.append('Address conflicts through mediation or dialogue')
        if len(affinity) > 0:
            recommendations.append('Leverage existing collaborative groups for projects')
        if 'Professional hierarchy' in themes:
            recommendations.append('Maintain clear organizational structure')

        insights['recommendations'] = recommendations

        # Summary
        total_entities = len(rel_data.get('entities', {}))
        total_relationships = len(rel_data.get('relationships', []))

        insights['summary'] = (
            f"Identified {total_entities} entities with {total_relationships} relationships. "
            f"Primary themes: {', '.join(themes[:3]) if themes else 'None detected'}. "
            f"Overall dynamics: {insights['interaction_dynamics']['overall_tone']}."
        )

        return insights

    def _determine_overall_tone(self, rel_types: Dict[str, int]) -> str:
        """Determine overall tone of relationships"""
        positive = rel_types.get('FRIEND_OF', 0) + rel_types.get('PARTNER_OF', 0) + rel_types.get('WORKS_FOR', 0)
        negative = rel_types.get('CONFLICT_WITH', 0)

        if negative > positive:
            return 'Tense or conflict-heavy'
        elif positive > negative:
            return 'Collaborative and positive'
        else:
            return 'Neutral or mixed'
