#!/usr/bin/env python3
"""
Relationship Tracker Analyzer

Tracks and analyzes relationships between entities, people, and concepts
across text sequences and conversation history.

Features:
- Entity relationship extraction
- Relationship strength scoring
- Temporal relationship tracking
- Relationship type classification
- Network analysis of entity connections
- Conflict and affinity detection
"""

import re
from typing import Dict, List, Any, Optional, Set, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict, Counter
import logging

logger = logging.getLogger(__name__)


@dataclass
class Entity:
    """Represents an entity (person, organization, concept, etc.)"""
    name: str
    entity_type: str  # PERSON, ORG, CONCEPT, OBJECT, etc.
    aliases: Set[str] = field(default_factory=set)
    first_seen: Optional[datetime] = None
    last_seen: Optional[datetime] = None
    mentions: int = 0


@dataclass
class Relationship:
    """Represents a relationship between two entities"""
    source_entity: str
    target_entity: str
    relationship_type: str  # WORKS_FOR, FRIEND_OF, CAUSES, RELATED_TO, etc.
    strength: float  # 0.0 to 1.0
    evidence: List[str] = field(default_factory=list)
    first_observed: Optional[datetime] = None
    last_observed: Optional[datetime] = None
    context: Optional[str] = None


@dataclass
class RelationshipAnalysis:
    """Complete relationship tracking analysis"""
    entities: Dict[str, Entity]
    relationships: List[Relationship]
    relationship_network: Dict[str, Dict[str, float]]
    relationship_types: Dict[str, int]
    strongest_relationships: List[Relationship]
    conflict_pairs: List[Tuple[str, str]]
    affinity_groups: List[List[str]]
    temporal_evolution: Dict[str, Any]
    confidence: float


class RelationshipTracker:
    """
    Tracks relationships between entities across text and conversations.

    Identifies:
    - Entity mentions and co-occurrences
    - Relationship types and strengths
    - Temporal patterns in relationships
    - Conflict and affinity detection
    - Network structure analysis
    """

    def __init__(self):
        # Common relationship patterns
        self.relationship_patterns = {
            'WORKS_FOR': [
                r'([A-Z][a-z]+)\s+(works for|employed by|joined)\s+([A-Z][A-Z\s]+)',
                r'([A-Z][a-z]+)\s+at\s+([A-Z][A-Z\s]+)',
                r'([A-Z][A-Z\s]+)\s+(hired|employed)\s+([A-Z][a-z]+)'
            ],
            'FRIEND_OF': [
                r'([A-Z][a-z]+)\s+(is|are)\s+(friends|friend)\s+with\s+([A-Z][a-z]+)',
                r'([A-Z][a-z]+)\s+(and|with)\s+([A-Z][a-z]+)\s+(are friends|friend)',
                r'([A-Z][a-z]+)\'s\s+friend\s+([A-Z][a-z]+)'
            ],
            'FAMILY_OF': [
                r'([A-Z][a-z]+)\s+(is|are)\s+(son|daughter|parent|sibling|cousin)\s+of\s+([A-Z][a-z]+)',
                r'([A-Z][a-z]+)\'s\s+(father|mother|brother|sister)\s+([A-Z][a-z]+)'
            ],
            'MANAGES': [
                r'([A-Z][a-z]+)\s+(manages|leads|oversees)\s+([A-Z][a-z]+)',
                r'([A-Z][a-z]+)\s+(manager|lead|director)\s+of\s+([A-Z][a-z]+)'
            ],
            'PARTNER_OF': [
                r'([A-Z][a-z]+)\s+(partners|partnered)\s+with\s+([A-Z][a-z]+)',
                r'([A-Z][a-z]+)\s+(and|with)\s+([A-Z][a-z]+)\s+(partner|collaborate)'
            ],
            'CONFLICT_WITH': [
                r'([A-Z][a-z]+)\s+(conflicts|disagrees|fights|argues)\s+with\s+([A-Z][a-z]+)',
                r'([A-Z][a-z]+)\s+(vs|against)\s+([A-Z][a-z]+)',
                r'([A-Z][a-z]+)\s+(opposes|against)\s+([A-Z][a-z]+)'
            ],
            'CAUSES': [
                r'([A-Z][a-z]+)\s+(causes|leads to|results in)\s+([A-Z][a-z]+)',
                r'([A-Z][a-z]+)\s+(because of|due to)\s+([A-Z][a-z]+)'
            ],
            'RELATED_TO': [
                r'([A-Z][a-z]+)\s+(related|connected|link|associated)\s+to\s+([A-Z][a-z]+)',
                r'([A-Z][a-z]+)\s+and\s+([A-Z][a-z]+)\s+(related|connected)'
            ]
        }

        # Entity type patterns
        self.entity_type_patterns = {
            'PERSON': [
                r'\b[A-Z][a-z]+\s+[A-Z][a-z]+\b',
                r'\b(?:Mr|Ms|Mrs|Dr|Prof)\.?\s+[A-Z][a-z]+\b'
            ],
            'ORGANIZATION': [
                r'\b[A-Z]{2,}\b(?:\s+[A-Z]{2,})*\b',
                r'\b(?:Inc|Corp|LLC|Ltd|Company|Corporation|Organization|Org)\b'
            ],
            'LOCATION': [
                r'\b(?:St|Ave|Road|Blvd)\.?\b',
                r'\b(?:Street|Avenue|Boulevard|Road)\b'
            ]
        }

        # Context window for relationship detection
        self.context_window = 50  # words before/after entity

    def analyze(
        self,
        text: str,
        conversation_history: Optional[List[str]] = None,
        timestamp: Optional[datetime] = None
    ) -> RelationshipAnalysis:
        """
        Analyze relationships in text.

        Args:
            text: Text to analyze
            conversation_history: Optional previous messages
            timestamp: Optional timestamp for tracking

        Returns:
            RelationshipAnalysis with complete relationship map
        """
        # Extract entities
        entities = self._extract_entities(text)

        # Extract relationships
        relationships = self._extract_relationships(text, entities, timestamp)

        # Build relationship network
        network = self._build_relationship_network(relationships)

        # Analyze relationship types
        type_counts = self._count_relationship_types(relationships)

        # Find strongest relationships
        strongest = self._find_strongest_relationships(relationships)

        # Detect conflicts
        conflicts = self._detect_conflicts(relationships)

        # Find affinity groups
        affinity = self._detect_affinity_groups(relationships)

        # Analyze temporal evolution
        temporal = self._analyze_temporal_evolution(relationships, timestamp)

        # Calculate confidence
        confidence = self._calculate_confidence(relationships, entities)

        return RelationshipAnalysis(
            entities=entities,
            relationships=relationships,
            relationship_network=network,
            relationship_types=type_counts,
            strongest_relationships=strongest,
            conflict_pairs=conflicts,
            affinity_groups=affinity,
            temporal_evolution=temporal,
            confidence=confidence
        )

    def _extract_entities(self, text: str) -> Dict[str, Entity]:
        """Extract entities from text"""
        entities = {}
        words = text.split()

        # Use Named Entity Recognition patterns (simplified)
        # In production, would use spaCy or similar NER tool

        # Extract PERSON entities
        for pattern in self.entity_type_patterns['PERSON']:
            matches = re.finditer(pattern, text)
            for match in matches:
                entity_name = match.group().strip()
                if entity_name not in entities:
                    entities[entity_name] = Entity(
                        name=entity_name,
                        entity_type='PERSON',
                        aliases=set()
                    )
                entities[entity_name].mentions += 1

        # Extract ORGANIZATION entities
        for pattern in self.entity_type_patterns['ORGANIZATION']:
            matches = re.finditer(pattern, text)
            for match in matches:
                entity_name = match.group().strip()
                if entity_name not in entities:
                    entities[entity_name] = Entity(
                        name=entity_name,
                        entity_type='ORGANIZATION',
                        aliases=set()
                    )
                entities[entity_name].mentions += 1

        return entities

    def _extract_relationships(
        self,
        text: str,
        entities: Dict[str, Entity],
        timestamp: Optional[datetime]
    ) -> List[Relationship]:
        """Extract relationships between entities"""
        relationships = []

        # For each relationship type pattern
        for rel_type, patterns in self.relationship_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    groups = match.groups()

                    if rel_type in ['WORKS_FOR', 'MANAGES', 'FRIEND_OF', 'PARTNER_OF', 'CONFLICT_WITH']:
                        if len(groups) >= 2:
                            source = groups[0].strip()
                            target = groups[1].strip()

                            # Check if entities exist
                            if source in entities and target in entities:
                                relationship = Relationship(
                                    source_entity=source,
                                    target_entity=target,
                                    relationship_type=rel_type,
                                    strength=1.0,
                                    evidence=[match.group()],
                                    first_observed=timestamp,
                                    last_observed=timestamp,
                                    context=self._extract_context(text, match.start(), match.end())
                                )
                                relationships.append(relationship)

        # Also detect co-occurrence relationships
        cooccurrence_rels = self._detect_cooccurrence(text, entities, timestamp)
        relationships.extend(cooccurrence_rels)

        return relationships

    def _detect_cooccurrence(
        self,
        text: str,
        entities: Dict[str, Entity],
        timestamp: Optional[datetime]
    ) -> List[Relationship]:
        """Detect relationships based on entity co-occurrence"""
        relationships = []
        entity_list = list(entities.keys())

        # Check pairs of entities
        for i, entity1 in enumerate(entity_list):
            for entity2 in entity_list[i+1:]:
                # Count co-occurrences within context window
                positions1 = [m.start() for m in re.finditer(re.escape(entity1), text)]
                positions2 = [m.start() for m in re.finditer(re.escape(entity2), text)]

                cooccurrence_count = 0
                evidence = []

                for pos1 in positions1:
                    for pos2 in positions2:
                        distance = abs(pos1 - pos2)
                        if distance <= self.context_window:
                            cooccurrence_count += 1
                            evidence.append(f"{entity1} and {entity2} within {distance} chars")

                # If co-occur frequently, infer relationship
                if cooccurrence_count >= 2:
                    strength = min(cooccurrence_count / 5.0, 1.0)

                    relationship = Relationship(
                        source_entity=entity1,
                        target_entity=entity2,
                        relationship_type='CO_OCCURS_WITH',
                        strength=strength,
                        evidence=evidence[:3],  # Limit evidence
                        first_observed=timestamp,
                        last_observed=timestamp,
                        context="Frequent co-occurrence"
                    )
                    relationships.append(relationship)

        return relationships

    def _extract_context(
        self,
        text: str,
        start: int,
        end: int,
        window: int = 50
    ) -> str:
        """Extract context around a match"""
        context_start = max(0, start - window)
        context_end = min(len(text), end + window)
        return text[context_start:context_end].strip()

    def _build_relationship_network(
        self,
        relationships: List[Relationship]
    ) -> Dict[str, Dict[str, float]]:
        """Build network representation of relationships"""
        network = defaultdict(lambda: defaultdict(float))

        for rel in relationships:
            # Add bidirectional edges with strength
            network[rel.source_entity][rel.target_entity] = max(
                network[rel.source_entity][rel.target_entity],
                rel.strength
            )
            network[rel.target_entity][rel.source_entity] = max(
                network[rel.target_entity][rel.source_entity],
                rel.strength
            )

        # Convert to regular dict
        return {k: dict(v) for k, v in network.items()}

    def _count_relationship_types(
        self,
        relationships: List[Relationship]
    ) -> Dict[str, int]:
        """Count occurrences of each relationship type"""
        return Counter(rel.relationship_type for rel in relationships)

    def _find_strongest_relationships(
        self,
        relationships: List[Relationship],
        top_n: int = 10
    ) -> List[Relationship]:
        """Find strongest relationships"""
        sorted_rels = sorted(relationships, key=lambda r: r.strength, reverse=True)
        return sorted_rels[:top_n]

    def _detect_conflicts(
        self,
        relationships: List[Relationship]
    ) -> List[Tuple[str, str]]:
        """Detect conflicting relationships"""
        conflicts = []

        # Group by entity pairs
        entity_pairs = defaultdict(list)
        for rel in relationships:
            pair = tuple(sorted([rel.source_entity, rel.target_entity]))
            entity_pairs[pair].append(rel)

        # Find pairs with conflicting relationship types
        for pair, rels in entity_pairs.items():
            types = set(rel.relationship_type for rel in rels)

            # Conflict indicators
            has_positive = any(t in ['FRIEND_OF', 'PARTNER_OF', 'WORKS_FOR']
                             for t in types)
            has_negative = 'CONFLICT_WITH' in types

            if has_positive and has_negative:
                conflicts.append(pair)

        return conflicts

    def _detect_affinity_groups(
        self,
        relationships: List[Relationship]
    ) -> List[List[str]]:
        """Detect groups of entities with positive relationships"""
        # Use connected components with positive relationships
        positive_rels = [r for r in relationships
                        if r.relationship_type in ['FRIEND_OF', 'FAMILY_OF', 'PARTNER_OF', 'WORKS_FOR']
                        and r.strength > 0.5]

        # Build graph
        graph = defaultdict(set)
        for rel in positive_rels:
            graph[rel.source_entity].add(rel.target_entity)
            graph[rel.target_entity].add(rel.source_entity)

        # Find connected components
        visited = set()
        groups = []

        for entity in graph:
            if entity not in visited:
                group = []
                self._dfs(graph, entity, visited, group)
                if len(group) >= 2:  # Only groups with 2+ entities
                    groups.append(group)

        return groups

    def _dfs(self, graph: Dict[str, Set[str]], node: str, visited: Set[str], group: List[str]):
        """Depth-first search for connected components"""
        visited.add(node)
        group.append(node)

        for neighbor in graph[node]:
            if neighbor not in visited:
                self._dfs(graph, neighbor, visited, group)

    def _analyze_temporal_evolution(
        self,
        relationships: List[Relationship],
        current_timestamp: Optional[datetime]
    ) -> Dict[str, Any]:
        """Analyze how relationships evolve over time"""
        if not current_timestamp:
            return {'status': 'no_temporal_data'}

        # Track relationship changes
        new_relationships = []
        strengthening = []
        weakening = []

        # For now, return basic temporal info
        # In production, would compare with historical data

        return {
            'new_relationships': len(new_relationships),
            'strengthening_count': len(strengthening),
            'weakening_count': len(weakening),
            'total_tracked': len(relationships),
            'analysis_timestamp': current_timestamp.isoformat()
        }

    def _calculate_confidence(
        self,
        relationships: List[Relationship],
        entities: Dict[str, Entity]
    ) -> float:
        """Calculate confidence in relationship analysis"""
        if not relationships or not entities:
            return 0.0

        # Factors:
        # 1. Number of explicit patterns found
        # 2. Evidence strength per relationship
        # 3. Entity frequency (more mentions = higher confidence)

        avg_evidence = sum(len(rel.evidence) for rel in relationships) / len(relationships)
        total_mentions = sum(ent.mentions for ent in entities.values())

        # Base confidence
        confidence = 0.3

        # Adjust based on evidence
        if avg_evidence > 1:
            confidence += 0.3

        # Adjust based on entity mentions
        if total_mentions > 10:
            confidence += 0.2

        # Adjust based on relationship count
        if len(relationships) > 5:
            confidence += 0.2

        return min(confidence, 1.0)
